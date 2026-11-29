"""Vectorized current-policy self-play rollout (one shared policy acts for every seat).

Each step: the acting seat (`current_player`) observes, samples a legal action, the env advances
and `refresh`es (candidates + mask). Rewards come from `rewards.make_reward_fn`: the squashed hand
result + feeding penalty at hand end, per-step shaping for the acting seat (scaled at runtime by
`shape_mult`). Returns are Monte-Carlo or GAE per seat (`rewards.compute_returns`); steps whose
hand never completes in-window are marked invalid.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..wrappers import reset_terminated
from . import network as net
from .rewards import make_reward_fn, compute_returns, SHAPING_DEFAULTS  # noqa: F401 (re-export)


def make_deal(env, curriculum_deal=None):
    vdeal = jax.vmap(env._deal)
    if curriculum_deal is None:
        return lambda key, difficulty, batch: vdeal(jax.random.split(key, batch))
    return curriculum_deal


def make_collect(env, num_steps: int, shaping: dict | None = None, curriculum_deal=None,
                 gamma: float = 1.0, gae_lambda: float = 0.95, use_gae: bool = False):
    """Jitted `collect(params, key, batch, difficulty, shape_mult) -> trajectory dict`."""
    split = jax.random.split
    raw_deal = make_deal(env, curriculum_deal)
    vtrans = jax.vmap(env._transition)
    vrefresh = env.batch_refresh
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vlogp = jax.vmap(net.log_prob)
    reward_fn = make_reward_fn(shaping or {})

    def collect(params, key, batch, difficulty, shape_mult=1.0):
        key, ik = split(key)
        states = vrefresh(raw_deal(ik, difficulty, batch))
        arangeB = jnp.arange(batch)

        def body(carry, _):
            states, key = carry
            actor = states.current_player
            mask = states.legal_action_mask
            obs = vobs(states, actor).astype(jnp.bfloat16)        # stored compactly (bf16)
            logits, value = vforward(params, obs)
            key, sk, rk = split(key, 3)
            actions = vsample(split(sk, batch), logits, mask)
            logp = vlogp(logits, mask, actions)
            stepped = vtrans(states, actions)
            hand_term, feed, shaped = reward_fn(states, stepped, actions, mask, actor, shape_mult)
            done = stepped.terminated
            states = vrefresh(reset_terminated(stepped, raw_deal(rk, difficulty, batch)))
            return (states, key), (obs, actions, logp, value, mask, actor, done,
                                   hand_term + feed, shaped, stepped.finisher)

        (states, key), traj = jax.lax.scan(body, (states, key), None, length=num_steps)
        obs, action, logp, value, mask, actor, done, term, shaped, fin = traj
        returns, valid = compute_returns(done, term, shaped, actor, value,
                                         gamma, gae_lambda, use_gae, arangeB)
        return {"obs": obs, "action": action, "logp": logp, "value": value, "mask": mask,
                "returns": returns, "valid": valid, "done": done, "fin": fin}

    return jax.jit(collect, static_argnums=(2,))
