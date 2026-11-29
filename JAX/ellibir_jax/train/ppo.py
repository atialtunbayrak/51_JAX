"""PPO loss + minibatched update over a self-play trajectory.

Standard clipped PPO with a value head and entropy bonus, on the flattened `[T*B]`
trajectory from `selfplay.collect`. Advantage = (Monte-Carlo return − value), normalized
over the *valid* samples (steps in completed hands). Invalid samples (incomplete trailing
hands) are zero-weighted everywhere. K epochs × `num_minibatches` SGD steps per update.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import optax

from . import network as net

_KEYS = ("obs", "action", "logp", "mask", "returns", "valid", "adv", "value")


def _flatten(traj: dict) -> dict:
    return {k: v.reshape((-1,) + v.shape[2:]) for k, v in traj.items()}


def _normalize_adv(flat: dict) -> jax.Array:
    adv = flat["returns"] - flat["value"]
    w = flat["valid"].astype(jnp.float32)
    n = w.sum() + 1e-8
    mean = (adv * w).sum() / n
    var = (((adv - mean) ** 2) * w).sum() / n
    return jnp.where(flat["valid"], (adv - mean) / (jnp.sqrt(var) + 1e-8), 0.0)


def _legal_logit_var(logits, mask):
    """Variance of the legal logits per sample (shift-invariant, like the policy itself)."""
    m = mask.astype(jnp.float32)
    n = m.sum(-1) + 1e-8
    mu = jnp.where(mask, logits, 0.0).sum(-1) / n
    return jnp.where(mask, (logits - mu[..., None]) ** 2, 0.0).sum(-1) / n


def _floor(logits, mask, hold, floor_p):
    """Exploration floor: hinge on -log P(hold set) above -log(floor_p) (0 once P(hold) >= floor_p),
    and P(hold set). Its gradient is a log-probability's: it does not vanish at saturation."""
    ml = jnp.where(mask, logits, -1e9)
    nll_h = jax.nn.logsumexp(ml, -1) - jax.nn.logsumexp(jnp.where(hold & mask, logits, -1e9), -1)
    hinge = jnp.maximum(nll_h + jnp.log(jnp.maximum(floor_p, 1e-12)), 0.0)
    return hinge, jnp.exp(-nll_h)


def _kick(logits, mask, rmask, fire):
    """-log P(the rule's allowed set) on the states where the rule fires, and the mean P there."""
    ml = jnp.where(mask, logits, -1e9)
    lse_all = jax.nn.logsumexp(ml, -1)
    lse_rule = jax.nn.logsumexp(jnp.where(rmask & mask, logits, -1e9), -1)
    nll = lse_all - lse_rule
    f = fire.astype(jnp.float32)
    nf = f.sum() + 1e-8
    return (nll * f).sum() / nf, (jnp.exp(-nll) * f).sum() / nf, f.mean()


def _loss(params, mb, clip, vf_coef, ent_coef, logit_coef=0.0, kick_coef=0.0, anchor_coef=0.0,
          floor_p=0.0, floor_coef=0.0, floor_gmin=-1e9, stop_anchor=0.0, dbl_floor_p=0.0,
          dbl_floor_coef=0.0, take_floor_p=0.0, take_floor_coef=0.0):
    logits, value = jax.vmap(net.forward, in_axes=(None, 0))(params, mb["obs"])
    new_logp = jax.vmap(net.log_prob)(logits, mb["mask"], mb["action"])
    ent = jax.vmap(net.entropy)(logits, mb["mask"])
    # logit-spread regularizer: trained policies saturate (go-out / opening slot logits ~160-250
    # above the alternatives, P = 1.000), where the softmax policy gradient and the entropy
    # gradient both vanish, so "keep closed for elden" etc. can never be explored or learned.
    # A penalty on the variance of the legal logits has a non-vanishing gradient there and pulls
    # the gap back to where an advantage can move it (equilibrium gap ~10 at coef 1e-5).
    lvar = _legal_logit_var(logits, mb["mask"])

    # numerically safe ratio: with saturated logits (go-outs ~180) an update can move the logp of
    # an action the policy never takes (another seat's move, weight 0) by > 88, so exp overflowed
    # to inf and inf x 0 = NaN poisoned the whole gradient. The
    # log-ratio is clamped (|x| > 20 is far outside the 0.8-1.2 clip anyway) and invalid samples
    # are masked with `where`, never multiplied by a zero weight.
    valid = mb["valid"]
    logratio = jnp.clip(new_logp - mb["logp"], -20.0, 20.0)
    ratio = jnp.exp(logratio)
    adv = mb["adv"]
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
    # clipped value loss (stabilizes against the value head over-shooting)
    v_clipped = mb["value"] + jnp.clip(value - mb["value"], -clip, clip)
    v_loss = 0.5 * jnp.maximum((value - mb["returns"]) ** 2,
                              (v_clipped - mb["returns"]) ** 2)

    w = valid.astype(jnp.float32)
    n = w.sum() + 1e-8
    pg_l = jnp.where(valid, pg, 0.0).sum() / n
    v_l = jnp.where(valid, v_loss, 0.0).sum() / n
    e_l = jnp.where(valid, ent, 0.0).sum() / n
    lv_l = jnp.where(valid, lvar, 0.0).sum() / n
    loss = pg_l + vf_coef * v_l - ent_coef * e_l
    if logit_coef:
        loss = loss + logit_coef * lv_l
    kick_m = {}
    if "rule_fire" in mb:
        # kickstarting toward the chase rule: imitation on the states where it fires,
        # weighted by the fired share so kick_coef is per fired sample relative to the PG loss
        k_l, k_agree, k_frac = _kick(logits, mb["mask"], mb["rule_mask"], mb["rule_fire"])
        loss = loss + kick_coef * k_l * k_frac
        if anchor_coef:
            # keep everything the rule does not cover where it was: the opening scorer is shared,
            # so imitation alone pulled openings down everywhere (1 update at kick 1.0: KL 0.25,
            # normal openings 50% -> 9% of seats, doubles 37% -> 78%). Squared log-ratio of the
            # taken actions on the non-fired samples (a PPO-penalty-style trust region).
            nfv = valid & ~mb["rule_fire"]
            anc = jnp.where(nfv, logratio ** 2, 0.0).sum() / (nfv.sum() + 1e-8)
            loss = loss + anchor_coef * anc
            kick_m["anchor"] = jax.lax.stop_gradient(anc)
        kick_m = {**kick_m, "kick_nll": jax.lax.stop_gradient(k_l), "kick_agree": jax.lax.stop_gradient(k_agree),
                  "kick_frac": k_frac}

    dec_m = {}
    if "dec_typ" in mb:
        # exploration floor at stop-or-hold decisions: a hinge log-barrier
        # that keeps P(hold set) >= floor_p where the solved gain model doesn't rule holding out.
        # At P(open) = 1.000 every reward gradient vanishes (softmax saturation); this term's
        # gradient doesn't (it is a log-probability), and it switches itself off at floor_p, so
        # the policy gradient -- graded by the real outcomes and the decision hint -- decides.
        dt = mb["dec_typ"]
        dec = (dt > 0) & valid
        is_d = dt == 4                     # first-double states: their own floor, no gain gate
        is_k = dt == 5                     # useful discard pickups: the take floor, no gain gate
        hinge, p_hold = _floor(logits, mb["mask"], mb["dec_hold"],
                               jnp.where(is_k, take_floor_p, jnp.where(is_d, dbl_floor_p, floor_p)))
        fl = dec & ~is_d & ~is_k & (mb["dec_gain"] > floor_gmin)
        loss = loss + floor_coef * jnp.where(fl, hinge, 0.0).sum() / n
        loss = loss + dbl_floor_coef * jnp.where(dec & is_d, hinge, 0.0).sum() / n
        loss = loss + take_floor_coef * jnp.where(dec & is_k, hinge, 0.0).sum() / n
        if stop_anchor:
            # keep the policy where it was everywhere else: lowering the opening logits (one shared
            # scorer) otherwise let 'declare double' take over at the next turn's draw (smoke #3:
            # doubles 37% -> 71% of seats in 3 updates). Squared log-ratio of the moves actually
            # played at non-decision states (PPO-penalty-style trust region).
            nd = valid & (dt == 0)
            anc = jnp.where(nd, logratio ** 2, 0.0).sum() / (nd.sum() + 1e-8)
            loss = loss + stop_anchor * anc

        def mean_or_nan(x, m):
            c = m.sum()
            return jnp.where(c > 0, jnp.where(m, x, 0.0).sum() / jnp.maximum(c, 1), jnp.nan)

        dec_m = {"dec_frac": dec.mean(), "anc_nd": jnp.where(valid & (dt == 0), logratio ** 2, 0.0).sum()
                 / (((dt == 0) & valid).sum() + 1e-8), "floor_on": mean_or_nan((hinge > 0).astype(jnp.float32), fl),
                 "p_hold_O": mean_or_nan(p_hold, dec & (dt == 1)),
                 "p_hold_G": mean_or_nan(p_hold, dec & (dt == 2)),
                 "p_hold_T": mean_or_nan(p_hold, dec & (dt == 3)),
                 "p_dbl_D": mean_or_nan(p_hold, dec & is_d),
                 "p_take_K": mean_or_nan(p_hold, dec & is_k)}
        dec_m = jax.tree_util.tree_map(jax.lax.stop_gradient, dec_m)

    approx_kl = jnp.where(valid, -logratio, 0.0).sum() / n
    # non-negative KL estimate (k3: (r - 1) - log r) for the target-KL guard
    kl3 = jnp.where(valid, (ratio - 1.0) - logratio, 0.0).sum() / n
    clipfrac = jnp.where(valid, (jnp.abs(ratio - 1.0) > clip).astype(jnp.float32), 0.0).sum() / n
    return loss, {"loss": loss, "pg": pg_l, "vf": v_l, "ent": e_l,
                  "kl": approx_kl, "kl3": kl3, "clipfrac": clipfrac, "lvar": jax.lax.stop_gradient(lv_l), **kick_m,
                  **dec_m}


def make_update(optimizer, epochs: int, num_minibatches: int,
                clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01,
                logit_coef: float = 0.0, anchor_coef: float = 0.0, floor_gmin: float = -1e9,
                target_kl: float = 0.0, stop_anchor: float = 0.0):
    """`target_kl` > 0: early stopping of the update (as in Spinning Up's PPO / SB3): once a
    minibatch measures the policy more than 1.5 x target_kl away from the rollout policy, the
    remaining minibatch steps of this update are skipped. Bounds how far one iteration can move
    the policy whatever the cause."""
    grad_fn = jax.value_and_grad(partial(_loss, logit_coef=float(logit_coef),
                                         anchor_coef=float(anchor_coef),
                                         floor_gmin=float(floor_gmin),
                                         stop_anchor=float(stop_anchor)), has_aux=True)

    def update(params, opt_state, traj, key, ent=None, actor_scale=1.0, kick=0.0, hint=0.0,
               floor_p=0.0, floor_coef=0.0, dbl_floor_p=0.0, dbl_floor_coef=0.0,
               take_floor_p=0.0, take_floor_coef=0.0):
        """`actor_scale` 0 = critic warm-up: the policy (actor) gets no gradient and no update,
        only the value net learns (used after a policy surgery / a new state distribution)."""
        ent = ent_coef if ent is None else ent                # runtime entropy bonus (annealable)
        a_s = jnp.asarray(actor_scale, jnp.float32)
        mask_actor = lambda tree: {**tree, "actor": jax.tree_util.tree_map(lambda x: x * a_s, tree["actor"])}
        # minibatches are gathered straight from the [T, B, ...] trajectory with (t, b) indices:
        # flattening first made XLA copy the whole (1.2 GB) observation block, which OOM'd the
        # 12 GB card after ~90 iterations of allocator fragmentation
        keys = _KEYS + tuple(k for k in ("rule_fire", "rule_mask", "dec_typ", "dec_gain", "dec_held",
                                           "dec_stopped", "dec_hold") if k in traj)
        flat = {k: traj[k] for k in keys if k != "adv"}
        flat["adv"] = _normalize_adv(flat)
        if "dec_typ" in flat:
            # decision hint: the fitted expected score gain of holding, added to
            # the advantage of the decision itself (+ if it held, - if it stopped). Credited to that
            # action only -- not a reward, so it can't leak into the value targets or be farmed.
            sign = jnp.where(flat["dec_held"], 1.0, jnp.where(flat["dec_stopped"], -1.0, 0.0))
            flat["adv"] = flat["adv"] + hint * jnp.clip(flat["dec_gain"] / 50.0, -1.0, 1.0) * sign
        T, Bsz = flat["obs"].shape[:2]
        N = T * Bsz
        mb_size = N // num_minibatches

        def epoch(carry, ek):
            params, opt_state, stop = carry
            perm = jax.random.permutation(ek, N)

            def step(carry, i):
                params, opt_state, stop = carry
                idx = jax.lax.dynamic_slice_in_dim(perm, i * mb_size, mb_size)
                ti, bi = idx // Bsz, idx % Bsz
                mb = {k: flat[k][ti, bi] for k in keys}
                (_, metrics), grads = grad_fn(params, mb, clip, vf_coef, ent, kick_coef=kick,
                                              floor_p=floor_p, floor_coef=floor_coef,
                                              dbl_floor_p=dbl_floor_p, dbl_floor_coef=dbl_floor_coef,
                                              take_floor_p=take_floor_p, take_floor_coef=take_floor_coef)
                # a minibatch whose gradient is not finite is skipped (params and Adam moments
                # kept) instead of poisoning the run; counted in the "skipped" metric
                finite = jnp.all(jnp.stack([jnp.isfinite(g).all() for g in jax.tree_util.tree_leaves(grads)]))
                stop = stop | ((target_kl > 0) & (metrics["kl3"] > 1.5 * target_kl))
                ok = finite & ~stop
                grads = mask_actor(jax.tree_util.tree_map(lambda g: jnp.where(ok, g, 0.0), grads))
                updates, new_opt = optimizer.update(grads, opt_state, params)
                new_params = optax.apply_updates(params, mask_actor(updates))
                params = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), new_params, params)
                opt_state = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), new_opt, opt_state)
                metrics = dict(metrics, skipped=1.0 - finite.astype(jnp.float32),
                               kl_stop=stop.astype(jnp.float32))
                return (params, opt_state, stop), metrics

            return jax.lax.scan(step, (params, opt_state, stop), jnp.arange(num_minibatches))

        (params, opt_state, _), metrics = jax.lax.scan(
            epoch, (params, opt_state, jnp.zeros((), bool)), jax.random.split(key, epochs))
        return params, opt_state, jax.tree_util.tree_map(jnp.nanmean, metrics)

    return jax.jit(update, donate_argnums=(2,))          # the trajectory's memory is reused
