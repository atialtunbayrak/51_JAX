"""Mixed-table self-play (#4): each seat is independently the current policy or one of the
hard-coded heuristics; one randomly chosen learner seat always plays the policy and trains, as do
any other seats the policy plays. Same rewards / returns as `selfplay`."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..wrappers import reset_terminated
from . import network as net, baselines
from .rewards import make_reward_fn, compute_returns
from .selfplay import make_deal


def make_mixed_collect(env, num_steps: int, shaping: dict | None = None, p_self: float = 0.4,
                       curriculum_deal=None, gamma: float = 1.0, gae_lambda: float = 0.95,
                       use_gae: bool = False, heur_weights: str = ""):
    """`collect(params, key, batch, difficulty, shape_mult) -> trajectory`."""
    P = env.P
    split = jax.random.split
    raw_deal = make_deal(env, curriculum_deal)
    vtrans = jax.vmap(env._transition)
    vrefresh = env.batch_refresh
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vlogp = jax.vmap(net.log_prob)
    vheur = [jax.vmap(fn) for fn in baselines.HEURISTICS.values()]
    H = len(vheur)
    # opponent mix: the all-in heuristics (elden-*) are easy reward -> low weight (config)
    w = [float(x) for x in heur_weights.split(",")] if heur_weights else [1.0] * H
    assert len(w) == H, f"mix_heur_weights needs {H} values ({list(baselines.HEURISTICS)})"
    probs = jnp.asarray([p_self] + [(1.0 - p_self) * x / sum(w) for x in w])
    reward_fn = make_reward_fn(shaping or {})

    def collect(params, key, batch, difficulty, shape_mult=1.0):
        key, ik, lk, ok = split(key, 4)
        states = vrefresh(raw_deal(ik, difficulty, batch))
        learner_seat = jax.random.randint(lk, (batch,), 0, P)
        seat_type = jax.random.choice(ok, 1 + H, (batch, P), p=probs)   # 0 = self, 1..H = heuristic
        arangeB = jnp.arange(batch)

        def body(carry, _):
            states, key = carry
            actor = states.current_player
            mask = states.legal_action_mask
            obs = vobs(states, actor).astype(jnp.bfloat16)        # stored compactly (bf16)
            logits, value = vforward(params, obs)
            key, sk, rk = split(key, 3)
            a_net = vsample(split(sk, batch), logits, mask)
            a_h = jnp.stack([vh(states, mask) for vh in vheur], 0)
            actor_type = seat_type[arangeB, actor]
            a_opp = jnp.where(actor_type == 0, a_net, a_h[jnp.clip(actor_type - 1, 0, H - 1), arangeB])
            is_learner = actor == learner_seat
            actions = jnp.where(is_learner, a_net, a_opp)
            logp = vlogp(logits, mask, actions)
            stepped = vtrans(states, actions)
            hand_term, feed, shaped = reward_fn(states, stepped, actions, mask, actor, shape_mult)
            done = stepped.terminated
            train_step = is_learner | (actor_type == 0)
            states = vrefresh(reset_terminated(stepped, raw_deal(rk, difficulty, batch)))
            return (states, key), (obs, actions, logp, value, mask, actor, done,
                                   hand_term + feed, shaped, stepped.finisher, train_step)

        (states, key), traj = jax.lax.scan(body, (states, key), None, length=num_steps)
        obs, action, logp, value, mask, actor, done, term, shaped, fin, train_step = traj
        returns, valid = compute_returns(done, term, shaped, actor, value,
                                         gamma, gae_lambda, use_gae, arangeB)
        return {"obs": obs, "action": action, "logp": logp, "value": value, "mask": mask,
                "returns": returns, "valid": valid & train_step, "done": done, "fin": fin}

    return jax.jit(collect, static_argnums=(2,))
