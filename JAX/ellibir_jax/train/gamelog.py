"""Game logging for behaviour analysis.

Every `log_every` iterations the trainer plays a batch of self-play games and appends one JSON
line per game (moves and outcome) to `{run}_games.jsonl`. scripts/diag/decode_games.py turns
them into readable moves and statistics.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp

from . import network as net


def make_logger(env, n_games: int, n_steps: int):
    vdeal = jax.vmap(env._deal)
    vrefresh = env.batch_refresh
    vobs = jax.vmap(env.observe)
    vtrans = jax.vmap(env._transition)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    P = env.P

    def roll(params, key):
        key, ik = jax.random.split(key)
        s = vrefresh(vdeal(jax.random.split(ik, n_games)))
        rec_score = jnp.zeros((n_games, P))
        rec_fin = jnp.full((n_games,), -1, jnp.int32)
        rec_ft = jnp.zeros((n_games,), jnp.int32)
        done0 = jnp.zeros((n_games,), bool)

        def body(carry, _):
            s, key, rec_score, rec_fin, rec_ft, done_before = carry
            actor, mask = s.current_player, s.legal_action_mask
            key, k = jax.random.split(key)
            a = vsample(jax.random.split(k, n_games), vforward(params, vobs(s, actor))[0], mask)
            st = vtrans(s, a)
            newly = st.terminated & (~done_before)
            rec_score = jnp.where(newly[:, None], st.score, rec_score)
            rec_fin = jnp.where(newly, st.finisher, rec_fin)
            rec_ft = jnp.where(newly, st.finish_type, rec_ft)
            done_now = done_before | st.terminated
            # freeze finished lanes (don't step a terminated game)
            st = jax.tree.map(
                lambda new, old: jnp.where(done_before.reshape((-1,) + (1,) * (new.ndim - 1)), old, new),
                st, s)
            st = vrefresh(st)
            return (st, key, rec_score, rec_fin, rec_ft, done_now), (actor, a, done_before)

        (s, key, rec_score, rec_fin, rec_ft, done_now), (actors, actions, done_pre) = jax.lax.scan(
            body, (s, key, rec_score, rec_fin, rec_ft, done0), None, length=n_steps)
        return {"actors": actors.T, "actions": actions.T, "done_pre": done_pre.T,   # [N, T]
                "score": rec_score, "finisher": rec_fin, "finish_type": rec_ft, "completed": done_now}

    return jax.jit(roll)


def write_games(path: str, it: int, out: dict) -> int:
    """Append one JSON line per game (moves truncated at the finish). Returns games written."""
    import numpy as np
    actors = np.asarray(out["actors"]); actions = np.asarray(out["actions"])
    done_pre = np.asarray(out["done_pre"]); score = np.asarray(out["score"])
    fin = np.asarray(out["finisher"]); ft = np.asarray(out["finish_type"])
    comp = np.asarray(out["completed"])
    n = 0
    with open(path, "a") as f:
        for g in range(actors.shape[0]):
            end = int(np.argmax(done_pre[g])) if done_pre[g].any() else actors.shape[1]
            moves = [[int(actors[g, t]), int(actions[g, t])] for t in range(end)]
            f.write(json.dumps({"it": int(it), "completed": bool(comp[g]),
                                "finisher": int(fin[g]), "finish_type": int(ft[g]),
                                "score": [int(x) for x in score[g]], "moves": moves}) + "\n")
            n += 1
    return n
