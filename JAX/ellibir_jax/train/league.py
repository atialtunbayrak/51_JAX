"""League / historical-opponent self-play (#3) - robustness against co-adaptation.

The non-learner seats play one frozen opponent (a pool snapshot, or with prob `p_self` the
current policy); the learner seat is randomised per game and only its transitions train.
Same rewards / returns as `selfplay`.
"""

from __future__ import annotations

import random as _random

import jax
import jax.numpy as jnp

from ..wrappers import reset_terminated
from . import network as net
from .rewards import make_reward_fn, compute_returns
from .selfplay import make_deal


class Pool:
    """Host-side ring buffer of frozen policy snapshots (param pytrees)."""

    def __init__(self, max_size: int = 8, p_self: float = 0.4, seed: int = 0):
        self.max_size = max_size
        self.p_self = p_self
        self.snaps: list = []
        self.rng = _random.Random(seed)

    def add(self, params):
        params = jax.tree_util.tree_map(lambda x: jax.lax.stop_gradient(x), params)
        if len(self.snaps) < self.max_size:
            self.snaps.append(params)
        else:
            self.snaps[self.rng.randrange(self.max_size)] = params

    def sample(self, current):
        if not self.snaps or self.rng.random() < self.p_self:
            return current
        return self.rng.choice(self.snaps)


def make_league_collect(env, num_steps: int, shaping: dict | None = None, curriculum_deal=None,
                        gamma: float = 1.0, gae_lambda: float = 0.95, use_gae: bool = False):
    """`collect(params, opp_params, key, batch, difficulty, shape_mult) -> trajectory`."""
    P = env.P
    split = jax.random.split
    raw_deal = make_deal(env, curriculum_deal)
    vtrans = jax.vmap(env._transition)
    vrefresh = env.batch_refresh
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vlogp = jax.vmap(net.log_prob)
    reward_fn = make_reward_fn(shaping or {})

    def collect(params, opp_params, key, batch, difficulty, shape_mult=1.0):
        key, ik, lk = split(key, 3)
        states = vrefresh(raw_deal(ik, difficulty, batch))
        learner_seat = jax.random.randint(lk, (batch,), 0, P)
        arangeB = jnp.arange(batch)

        def body(carry, _):
            states, key = carry
            actor = states.current_player
            mask = states.legal_action_mask
            obs = vobs(states, actor).astype(jnp.bfloat16)        # stored compactly (bf16)
            cur_logits, value = vforward(params, obs)
            opp_logits, _ = vforward(opp_params, obs)
            is_learner = actor == learner_seat
            logits = jnp.where(is_learner[:, None], cur_logits, opp_logits)
            key, sk, rk = split(key, 3)
            actions = vsample(split(sk, batch), logits, mask)
            logp = vlogp(cur_logits, mask, actions)
            stepped = vtrans(states, actions)
            hand_term, feed, shaped = reward_fn(states, stepped, actions, mask, actor, shape_mult)
            done = stepped.terminated
            states = vrefresh(reset_terminated(stepped, raw_deal(rk, difficulty, batch)))
            return (states, key), (obs, actions, logp, value, mask, actor, done,
                                   hand_term + feed, shaped, stepped.finisher, is_learner)

        (states, key), traj = jax.lax.scan(body, (states, key), None, length=num_steps)
        obs, action, logp, value, mask, actor, done, term, shaped, fin, is_learner = traj
        returns, valid = compute_returns(done, term, shaped, actor, value,
                                         gamma, gae_lambda, use_gae, arangeB)
        return {"obs": obs, "action": action, "logp": logp, "value": value, "mask": mask,
                "returns": returns, "valid": valid & is_learner, "done": done, "fin": fin}

    return jax.jit(collect, static_argnums=(3,))
