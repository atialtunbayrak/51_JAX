"""11-hand match training against a mix of opponents.

Every lane plays full matches; the dealer rotates and the running score is part of the
observation. At match start each seat gets a type for the whole match: the learning policy, a
heuristic bot, or a frozen network (an outside agent or a snapshot of this run). Rewards are the
per-hand result, the feeding and shaping terms, and a placement reward. The optional big-finish
deck (`special_deal`) deals one seat a hand close to a big finish.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import network as net, baselines, chase_rule, stopping
from ..action import A_DECLARE_DOUBLE, A_BLOCK, A_COUNTER, A_TAKE_DISCARD
from .rewards import make_reward_fn, compute_returns
from .match import _placement, with_match


def soft_placement(ms, hands_done, n_rounds, sigma):
    """[B, P] soft expected placement in [-1, 1] from the tally `ms` [B, P] with `hands_done` [B]
    of `n_rounds` played: mean over opponents j of tanh((s_j - s_i) / (sigma * sqrt(hands left))),
    exactly the hard placement (`match._placement`) once no hands are left. 0 at an equal tally."""
    P = ms.shape[1]
    rem = (n_rounds - hands_done).astype(jnp.float32)
    diff = ms[:, None, :] - ms[:, :, None]                           # [b, i, j] = s_j - s_i
    scale = sigma * jnp.sqrt(jnp.maximum(rem, 1e-6))
    v = jnp.where((rem <= 0)[:, None, None], jnp.sign(diff), jnp.tanh(diff / scale[:, None, None]))
    eye = jnp.eye(P, dtype=bool)
    return jnp.where(eye[None], 0.0, v).sum(-1) / (P - 1)


def make_mixed_match_collect(env, num_steps: int, shaping: dict | None = None, p_self: float = 0.4,
                             p_frozen=(0.0,), heur_weights: str = "", n_rounds: int = 11,
                             match_coef: float = 0.5, gamma: float = 1.0, gae_lambda: float = 0.95,
                             use_gae: bool = True, special_deck=None, mc_actions=(),
                             match_reward: str = "final", match_sigma: float = 100.0,
                             rule_rows=None, stop_coef=None, stop_o_min=-1e9, rand_table=0.0,
                             deal_k=0, dec_k=0, dbl_floor=False, dbl_floor_pairs=0, take_floor=False,
                             **_unused):
    """Returns `(init_carry(key, batch), collect(params, frozen, carry, key, difficulty, shape_mult))`
    where `frozen` is a tuple of `len(p_frozen)` param trees.

    `match_reward`: "final" adds the placement reward at match end only; "potential" gives every
    hand `match_coef` x the change of a soft expected placement
    Phi = mean_j tanh((score_j - score_i) / (match_sigma * sqrt(hands left))), which sums to the
    same match total but credits each hand with the swing it caused.

    `stop_coef` (the fitted gain model) records every stop-or-hold decision of a training seat
    (type, predicted gain of holding, held or stopped, hold action set) for the update's hint and
    exploration floor; hold decisions use the Monte Carlo return as their target. `dbl_floor` and
    `take_floor` mark first-double and useful-pickup states for their own floors.
    `rand_table` is the share of matches whose other seats are drawn uniformly over all types.
    `deal_k` / `dec_k` > 0 are speed-ups with identical results (deal and analyse only the tables
    that need it)."""
    P = env.P
    assert match_reward in ("final", "potential"), match_reward
    split = jax.random.split
    vdeal = jax.vmap(env._deal)
    vdeal_deck = jax.vmap(lambda k, d, dk: env._deal(k, d, deck=dk))
    vtrans = jax.vmap(env._transition)
    vrefresh = env.batch_refresh
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vlogp = jax.vmap(net.log_prob)
    vheur = [jax.vmap(fn) for fn in baselines.HEURISTICS.values()]
    H = len(vheur)
    p_frozen = tuple(float(x) for x in (p_frozen if isinstance(p_frozen, (tuple, list)) else (p_frozen,)))
    NF = len(p_frozen)
    w = [float(x) for x in heur_weights.split(",")] if heur_weights else [1.0] * H
    assert len(w) == H, f"mix_heur_weights needs {H} values ({list(baselines.HEURISTICS)})"
    p_heur = 1.0 - p_self - sum(p_frozen)
    assert p_heur >= -1e-6, "p_self + p_frozen must be <= 1"
    probs = jnp.asarray([p_self] + [max(p_heur, 0.0) * x / sum(w) for x in w] + list(p_frozen))
    reward_fn = make_reward_fn(shaping or {})
    unopened = (shaping or {}).get("unopened_finish_pen", 30.0)
    vspecial = jax.vmap(special_deck) if special_deck is not None else None
    # chase rule (chase_rule.py): where it fires, the trajectory carries the rule's action
    # mask so the update can pull the policy toward it (kickstarting); behaviour is unchanged
    vrule = (jax.vmap(lambda s, a: chase_rule.rule_mask(s, a, rule_rows))
             if rule_rows is not None else None)
    vdec = jax.vmap(stopping.decision) if stop_coef is not None else None
    vdec_type = jax.vmap(stopping.decision_type)
    vtake_dec = jax.vmap(stopping.take_decision)
    vpairs_held = jax.vmap(stopping.pairs_held)

    def _pick(a, b, cond):
        return jax.tree.map(lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)

    def _deal(key, dealer, mscore, hidx, learner):
        b = dealer.shape[0]
        k1, k2 = split(key)
        if vspecial is None:
            st = vdeal(split(k1, b), dealer)
            sseat, sroute = jnp.full((b,), -1, jnp.int32), jnp.zeros((b,), jnp.int32)
        else:
            deck, use, sroute, sseat = vspecial(split(k2, b), dealer, learner)
            st = vdeal_deck(split(k1, b), dealer, deck)
            sroute = sroute.astype(jnp.int32)
            sseat = sseat.astype(jnp.int32)
        return with_match(st, mscore, hidx, n_rounds), sseat, sroute

    def _deal_into(key, done, base, sseat, sroute, dealer, mscore, hidx, learner):
        """`base` with a fresh hand dealt at the `done` tables (same hands as `_deal` there)."""
        b = done.shape[0]

        def full():
            fresh, fs, fr = _deal(key, dealer, mscore, hidx, learner)
            return _pick(fresh, base, done), jnp.where(done, fs, sseat), jnp.where(done, fr, sroute)

        if deal_k <= 0 or deal_k >= b:
            return full()

        def compact():
            k1, k2 = split(key)
            idx = jnp.nonzero(done, size=deal_k, fill_value=0)[0]
            if vspecial is None:
                st = vdeal(split(k1, b)[idx], dealer[idx])
                fs, fr = jnp.full((deal_k,), -1, jnp.int32), jnp.zeros((deal_k,), jnp.int32)
            else:
                deck, use, fr, fs = vspecial(split(k2, b)[idx], dealer[idx], learner[idx])
                st = vdeal_deck(split(k1, b)[idx], dealer[idx], deck)
                fr, fs = fr.astype(jnp.int32), fs.astype(jnp.int32)
            st = with_match(st, mscore[idx], hidx[idx], n_rounds)
            tgt = jnp.where(jnp.arange(deal_k) < done.sum(), idx, b)   # padding rows are dropped
            merged = jax.tree.map(lambda f, x: f.at[tgt].set(x.astype(f.dtype), mode="drop"), base, st)
            return merged, sseat.at[tgt].set(fs, mode="drop"), sroute.at[tgt].set(fr, mode="drop")

        return jax.lax.cond(done.sum() > deal_k, full, compact)

    def _dec_rows(states, actor, need):
        """vdec where `need`; elsewhere type 0, stop = hold = the legal mask, feats 0."""
        b = need.shape[0]
        if dec_k <= 0 or dec_k >= b:
            return vdec(states, actor)

        def compact():
            idx = jnp.nonzero(need, size=dec_k, fill_value=0)[0]
            t, st_, ho, fe = vdec(jax.tree.map(lambda x: x[idx], states), actor[idx])
            tgt = jnp.where(jnp.arange(dec_k) < need.sum(), idx, b)
            m = states.legal_action_mask
            return (jnp.zeros((b,), t.dtype).at[tgt].set(t, mode="drop"),
                    m.at[tgt].set(st_, mode="drop"), m.at[tgt].set(ho, mode="drop"),
                    jnp.zeros((b,) + fe.shape[1:], fe.dtype).at[tgt].set(fe, mode="drop"))

        return jax.lax.cond(need.sum() > dec_k, lambda: vdec(states, actor), compact)

    def _new_seats(key, batch, pr=None):
        lk, ok = split(key)
        seats = jax.random.choice(ok, 1 + H + NF, (batch, P), p=probs if pr is None else pr)
        if rand_table > 0:    # fully random tables: every seat type equally likely (heuristics included)
            tk, uk = split(jax.random.fold_in(key, 7))
            uni = jax.random.randint(uk, (batch, P), 0, 1 + H + NF)
            seats = jnp.where(jax.random.bernoulli(tk, rand_table, (batch,))[:, None], uni, seats)
        return seats, jax.random.randint(lk, (batch,), 0, P)

    def init_carry(key, batch):
        dk, sk, rk = split(key, 3)
        mscore, hidx = jnp.zeros((batch, P)), jnp.zeros((batch,), jnp.int32)
        dealer = jax.random.randint(rk, (batch,), 0, P)
        seat_type, learner = _new_seats(sk, batch)
        st, sseat, sroute = _deal(dk, dealer, mscore, hidx, learner)
        return (vrefresh(st), mscore, hidx, dealer, seat_type, learner, sseat, sroute)

    def collect(params, frozen, carry, key, difficulty, shape_mult=1.0, probs_now=None):
        del difficulty                                   # no difficulty curriculum in match play
        frozen = tuple(frozen) if isinstance(frozen, (tuple, list)) else (frozen,)
        assert len(frozen) == NF, f"need {NF} frozen param trees, got {len(frozen)}"
        states0, mscore0, hidx0, dealer0, seat0, learner0, sseat0, sroute0 = carry
        batch = mscore0.shape[0]
        arangeB = jnp.arange(batch)

        def body(c, _):
            states, key, mscore, hidx, dealer, seat_type, learner, sseat, sroute = c
            actor = states.current_player
            mask = states.legal_action_mask
            obs = vobs(states, actor).astype(jnp.bfloat16)        # stored compactly (bf16)
            logits, value = vforward(params, obs)
            key, sk, fk, rk, nk = split(key, 5)
            a_net = vsample(split(sk, batch), logits, mask)
            fks = split(fk, NF)
            a_frz = jnp.stack([vsample(split(fks[i], batch), vforward(frozen[i], obs)[0], mask)
                               for i in range(NF)], 0)                 # [NF, B]
            a_h = jnp.stack([vh(states, mask) for vh in vheur], 0)
            atype = seat_type[arangeB, actor]
            a_opp = jnp.where(atype == 0, a_net,
                              jnp.where(atype > H, a_frz[jnp.clip(atype - H - 1, 0, NF - 1), arangeB],
                                        a_h[jnp.clip(atype - 1, 0, H - 1), arangeB]))
            is_learner = actor == learner
            actions = jnp.where(is_learner, a_net, a_opp)
            logp = vlogp(logits, mask, actions)
            stepped = vtrans(states, actions)
            hand_term, feed, shaped = reward_fn(states, stepped, actions, mask, actor, shape_mult)

            done = stepped.terminated
            caught = (~stepped.opened) & (stepped.finisher[:, None] >= 0)
            mscore_n = mscore + jnp.where(done[:, None], stepped.score + unopened * caught, 0.0)
            hidx_n = hidx + done.astype(jnp.int32)
            match_done = hidx_n >= n_rounds
            if match_reward == "potential":
                dphi = (soft_placement(mscore_n, hidx_n, n_rounds, match_sigma)
                        - soft_placement(mscore, hidx, n_rounds, match_sigma))
                bonus = jnp.where(done[:, None], match_coef * dphi, 0.0)
            else:
                bonus = jnp.where(match_done[:, None], match_coef * _placement(mscore_n), 0.0)
            term = hand_term + feed + bonus
            train_step = is_learner | (atype == 0)
            # is the special seat played by the current policy (learner or a policy seat)?
            stype = (sseat >= 0) & ((seat_type[arangeB, jnp.maximum(sseat, 0)] == 0) | (sseat == learner))
            hand_info = (sseat, sroute, stype, stepped.finisher, stepped.finish_type,
                         stepped.tur_declared)

            # next hand: the dealer rotates; a finished match resets the tally and the seats
            mscore_n = jnp.where(match_done[:, None], 0.0, mscore_n)
            hidx_n = jnp.where(match_done, 0, hidx_n)
            dealer_n = jnp.where(done, (dealer + 1) % P, dealer)
            st_new, ln_new = _new_seats(nk, batch, probs_now)
            seat_n = jnp.where(match_done[:, None], st_new, seat_type)
            learner_n = jnp.where(match_done, ln_new, learner)
            merged, sseat_n, sroute_n = _deal_into(rk, done, stepped, sseat, sroute, dealer_n, mscore_n,
                                                   hidx_n, learner_n)
            nxt = vrefresh(merged)
            extra = {}
            if vrule is not None:
                extra["rule"] = vrule(states, actor)
            if vdec is not None:
                is_dbl = (actions == A_DECLARE_DOUBLE) | (actions == A_BLOCK) | (actions == A_COUNTER)
                closed_now = ~states.opened[arangeB, actor] & ~states.is_double[arangeB, actor]
                if dec_k > 0:
                    need = (vdec_type(states, actor) > 0) | (is_dbl & closed_now)
                    dtyp, dstop, dhold, dfeat = _dec_rows(states, actor, need)
                else:
                    dtyp, dstop, dhold, dfeat = vdec(states, actor)
                dgain = stopping.gain(dfeat, dtyp, stop_coef)
                # open-or-build counts as a decision only where the model's gain is >= stop_o_min
                # (the strong region: big margins survive the agent's own play after a hold);
                # elsewhere it is an ordinary state, held where it was by the anchor
                dtyp = jnp.where((dtyp == 1) & (dgain < stop_o_min), 0, dtyp)
                # a HOLD = a move from the hold set: a discard from outside the best melds (O),
                # throwing back the x2 hand's spare (G), declaring tur (T)
                held = dhold[arangeB, actions] & (dtyp > 0)
                stopped = dstop[arangeB, actions] & (dtyp > 0)
                # going double with a hand worth building (the O model: holding gains) is graded as
                # stopping early -- the solver's holds never doubled, and without this the agent held
                # and then escaped into doubles
                g_build = stopping.gain(dfeat, jnp.ones_like(dtyp), stop_coef)
                dbl_dec = is_dbl & closed_now & (g_build > jnp.maximum(stop_o_min, 0.0)) & (dtyp != 3)
                dtyp = jnp.where(dbl_dec, 1, dtyp)
                dgain = jnp.where(dbl_dec, g_build, dgain)
                stopped = stopped | dbl_dec
                held = held & ~dbl_dec
                if dbl_floor:
                    # type 4 'D': a first double is possible -- legal, the seat closed, no other
                    # seat double yet. Only the double floor uses it (no hint: held / stopped stay
                    # False, no MC target); its hold set is declaring double
                    other_dbl = (states.is_double & (jnp.arange(P)[None, :] != actor[:, None])).any(-1)
                    t4 = (states.legal_action_mask[arangeB, A_DECLARE_DOUBLE] & closed_now & ~other_dbl
                          & (dtyp == 0))
                    if dbl_floor_pairs > 0:
                        # only with pair material (look[4]: formable pairs, jokers and a showable
                        # goesterge pair counted; it describes the seat on turn = the actor here)
                        t4 = t4 & (vpairs_held(states) >= dbl_floor_pairs)
                    dtyp = jnp.where(t4, 4, dtyp)
                    dgain = jnp.where(t4, 0.0, dgain)
                    one = jnp.zeros_like(dhold[0]).at[A_DECLARE_DOUBLE].set(True)
                    dhold = jnp.where(t4[:, None], one[None, :], dhold)
                if take_floor:
                    # type 5 'K': a useful discard pickup is possible -- before drawing, taking
                    # is legal, and the seat is closed and normal and can open with the card (the
                    # engine's look-ahead; any other closed take forces a double), or a declared
                    # double the card gives a pair. Only the take floor uses it (no hint, no MC
                    # target); its hold set is taking the discard. It replaces type 4 there
                    t5 = vtake_dec(states, actor) & ((dtyp == 0) | (dtyp == 4))
                    dtyp = jnp.where(t5, 5, dtyp)
                    dgain = jnp.where(t5, 0.0, dgain)
                    one_t = jnp.zeros_like(dhold[0]).at[A_TAKE_DISCARD].set(True)
                    dhold = jnp.where(t5[:, None], one_t[None, :], dhold)
                extra["dec"] = (dtyp.astype(jnp.int8), dgain, held, stopped, dhold)
            return ((nxt, key, mscore_n, hidx_n, dealer_n, seat_n, learner_n, sseat_n, sroute_n),
                    ((obs, actions, logp, value, mask, actor, done, term, shaped, stepped.finisher,
                      train_step, match_done, hand_info), extra))

        init = (states0, key, mscore0, hidx0, dealer0, seat0, learner0, sseat0, sroute0)
        (states, key, mscore, hidx, dealer, seat_type, learner, sseat, sroute), traj = jax.lax.scan(
            body, init, None, length=num_steps)
        (obs, action, logp, value, mask, actor, done, term, shaped, fin, train_step, mdone, hinfo), extra = traj
        returns, valid = compute_returns(done, term, shaped, actor, value,
                                         gamma, gae_lambda, use_gae, arangeB)
        dec_hold_mc = (extra["dec"][2] if "dec" in extra else jnp.zeros_like(done))
        if mc_actions or "dec" in extra:
            # these actions start a long stretch the critic has barely seen (a frozen tur hand,
            # ~15 forced decisions): GAE's bootstraps were biased by -0.8 there, which erased tur's
            # real edge over going out x4 (MC +1.88 vs +1.06). Their target is the Monte Carlo
            # return instead (lambda = 1: unbiased, independent of the critic along the way).
            mc, _ = compute_returns(done, term, shaped, actor, value, gamma, 1.0, use_gae, arangeB)
            # hold decisions start a long closed stretch too: same Monte Carlo target
            use_mc = jnp.isin(action, jnp.asarray(mc_actions or (-1,), jnp.int32)) | dec_hold_mc
            returns = jnp.where(use_mc, mc, returns)
        sseat_t, sroute_t, stype_t, fin_t, ft_t, tur_t = hinfo
        out = {"obs": obs, "action": action, "logp": logp, "value": value, "mask": mask,
               "returns": returns, "valid": valid & train_step, "done": done, "fin": fin,
               "match_done": mdone, "spec_seat": sseat_t, "spec_route": sroute_t,
               "spec_type": stype_t, "finish_type": ft_t, "tur_declared": tur_t}
        if "rule" in extra:
            rfire, rmask = extra["rule"]
            out["rule_fire"] = rfire & valid & train_step
            out["rule_mask"] = rmask
        if "dec" in extra:
            dtyp, dgain, dheld, dstopped, dhold = extra["dec"]
            dv = valid & train_step & (dtyp > 0)
            out["dec_typ"] = jnp.where(dv, dtyp, 0).astype(jnp.int8)
            out["dec_gain"] = jnp.where(dv, dgain, 0.0)
            out["dec_held"] = dheld & dv
            out["dec_stopped"] = dstopped & dv
            out["dec_hold"] = dhold
        return out, (states, mscore, hidx, dealer, seat_type, learner, sseat, sroute)

    return init_carry, jax.jit(collect)
