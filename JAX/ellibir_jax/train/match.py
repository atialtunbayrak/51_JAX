"""11-hand match self-play: every seat is the policy and the reward comes at match end.

The running match score is written into each new hand's state, so the policy can see when to
push and when to play safe. The reward is rank-based in [-1, 1] (`placement=True`) or
-ln(1 + total/100). Matches span many rollouts, so `collect` carries state and GAE bootstraps
at the rollout boundary.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..wrappers import reset_terminated  # noqa: F401
from . import network as net
from .rewards import make_reward_fn, compute_returns
from .selfplay import make_deal


def _placement(match_score):
    diff = match_score[:, None, :] - match_score[:, :, None]      # diff[i,j] = score_j - score_i
    eye = jnp.eye(match_score.shape[1], dtype=bool)
    return jnp.where(eye[None], 0.0, jnp.sign(diff)).sum(-1) / (match_score.shape[1] - 1)


def with_match(states, mscore, hidx, n_rounds):
    """Write the running match tally into (batched) states for the observation."""
    return states.replace(match_score=mscore.astype(jnp.int32),
                          hands_left=(n_rounds - hidx).astype(jnp.int32))


def make_match_collect(env, num_steps: int, shaping: dict | None = None, curriculum_deal=None,
                       gamma: float = 1.0, gae_lambda: float = 0.95, use_gae: bool = True,
                       n_rounds: int = 11, placement: bool = True):
    """Returns `(init_carry(key, batch), collect(params, carry, key, difficulty, shape_mult))`."""
    split = jax.random.split
    sh = shaping or {}
    raw_deal = make_deal(env, curriculum_deal)
    vtrans = jax.vmap(env._transition)
    vrefresh = env.batch_refresh
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vlogp = jax.vmap(net.log_prob)
    reward_fn = make_reward_fn(sh)
    zero_sum = sh.get("reward_mode", "absolute") == "zero_sum"
    unopened = sh.get("unopened_finish_pen", 30.0)

    def _pick(a, b, cond):
        return jax.tree.map(lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)

    def init_carry(key, batch):
        P = env.P
        mscore, hidx = jnp.zeros((batch, P)), jnp.zeros((batch,), jnp.int32)
        states = vrefresh(with_match(raw_deal(key, 0.0, batch), mscore, hidx, n_rounds))
        return (states, mscore, hidx)

    def collect(params, carry, key, difficulty, shape_mult=1.0):
        states0, mscore0, hidx0 = carry
        batch = mscore0.shape[0]
        arangeB = jnp.arange(batch)

        def body(c, _):
            states, key, mscore, hidx = c
            actor = states.current_player
            mask = states.legal_action_mask
            obs = vobs(states, actor).astype(jnp.bfloat16)        # stored compactly (bf16)
            logits, value = vforward(params, obs)
            key, sk, rk = split(key, 3)
            actions = vsample(split(sk, batch), logits, mask)
            logp = vlogp(logits, mask, actions)
            stepped = vtrans(states, actions)
            _hand, feed, shaped = reward_fn(states, stepped, actions, mask, actor, shape_mult)

            hand_done = stepped.terminated
            caught = (~stepped.opened) & (stepped.finisher[:, None] >= 0)
            hand_pen = stepped.score + unopened * caught
            mscore_n = mscore + jnp.where(hand_done[:, None], hand_pen, 0.0)
            hidx_n = hidx + hand_done.astype(jnp.int32)
            match_done = hidx_n >= n_rounds
            if placement:
                tval = _placement(mscore_n)
            else:
                tval = -jnp.log1p(mscore_n / 100.0)
                if zero_sum:
                    tval = tval - tval.mean(1, keepdims=True)
            term = jnp.where(match_done[:, None], tval, 0.0) + feed

            mscore_n = jnp.where(match_done[:, None], 0.0, mscore_n)
            hidx_n = jnp.where(match_done, 0, hidx_n)
            fresh = with_match(raw_deal(rk, difficulty, batch), mscore_n, hidx_n, n_rounds)
            nxt = vrefresh(_pick(fresh, stepped, hand_done))
            # a hand ended (not the match): GAE needs the episode boundary only at match end
            return (nxt, key, mscore_n, hidx_n), (obs, actions, logp, value, mask, actor,
                                                  match_done, term, shaped, stepped.finisher)

        (states, key, mscore, hidx), traj = jax.lax.scan(
            body, (states0, key, mscore0, hidx0), None, length=num_steps)
        obs, action, logp, value, mask, actor, done, term, shaped, fin = traj
        returns, valid = compute_returns(done, term, shaped, actor, value,
                                         gamma, gae_lambda, use_gae, arangeB)
        return ({"obs": obs, "action": action, "logp": logp, "value": value, "mask": mask,
                 "returns": returns, "valid": valid, "done": done, "fin": fin},
                (states, mscore, hidx))

    return init_carry, jax.jit(collect, static_argnums=(3,))
