"""Batched random rollouts, the throughput benchmark and the card-conservation check.

Run `python JAX/run_demo.py` from the repo root.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from .env import EllibirEnv
from .state import State
from .wrappers import reset_terminated
from . import tables


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sample_action(key: jax.Array, mask: jax.Array) -> jax.Array:
    """Uniformly sample one legal action under a boolean mask."""
    logits = jnp.where(mask, 0.0, -1e9)
    return jax.random.categorical(key, logits).astype(jnp.int32)


def card_total(s) -> int:
    """Host-side 106-card conservation check for a single game."""
    remaining_stock = int(s.stock_top) + 1
    hands = int(np.asarray(s.hands).sum())
    discard = int(s.discard_len)
    ids = np.asarray(s.meld_ids).reshape(-1)
    table = int(tables.MELD_SIZE_NP[ids[ids >= 0]].sum())
    pairs = int(np.asarray(s.pair_cards).sum())              # laid pairs (doubles) count too
    return hands + remaining_stock + discard + table + pairs


# --------------------------------------------------------------------------- #
# single-game validation: one game step by step, the invariant checked on the host every step
# --------------------------------------------------------------------------- #
def play_one(env: EllibirEnv, key: jax.Array, max_steps: int = 4000):
    init, step = jax.jit(env.init), jax.jit(env.step)    # eager stepping is far too slow
    state = init(key)
    assert card_total(state) == 106, "deal broke conservation"
    steps = 0
    while not bool(state.terminated) and steps < max_steps:
        mask = state.legal_action_mask           # mask is now carried in the state
        assert bool(mask.any()), f"no legal action (phase {int(state.phase)})"
        key, sub = jax.random.split(key)
        action = sample_action(sub, mask)
        state = step(state, action)
        assert card_total(state) == 106, f"conservation broke at step {steps}"
        steps += 1
    assert bool(state.terminated), "game did not terminate"
    return state, steps


# --------------------------------------------------------------------------- #
# batched rollout (jit + vmap + scan), with auto-reset
# --------------------------------------------------------------------------- #
def make_rollout(env: EllibirEnv, num_steps: int):
    vinit = jax.vmap(env.init)                  # full deal (with mask) for the very first states
    vdeal = jax.vmap(env._deal)                 # lean deal (no mask) for in-loop re-deals
    vtrans = jax.vmap(env._transition)          # lean transition (no mask)
    vrefresh = env.batch_refresh         # mask computed exactly once per step
    vsample = jax.vmap(sample_action)

    def rollout(key: jax.Array, batch: int):
        key, ik = jax.random.split(key)
        states = vinit(jax.random.split(ik, batch))

        def body(carry, _):
            states, key = carry
            key, rk, ak = jax.random.split(key, 3)
            # states entering the body are live and carry a valid mask
            actions = vsample(jax.random.split(ak, batch), states.legal_action_mask)
            prev_to_act = states.to_act
            states = vtrans(states, actions)
            finished = states.terminated
            # a *turn* ends when the actor advances or the hand ends (not every
            # atomic action: draw/stage/open/lay-off keep the same player on the clock)
            turn_ended = (states.to_act != prev_to_act) | finished
            # post-step auto-reset: re-deal finished hands, then compute the mask ONCE
            states = reset_terminated(states, vdeal(jax.random.split(rk, batch)))
            states = vrefresh(states)
            return (states, key), (finished.sum(), turn_ended.sum())

        (states, _), (finishes, turns) = jax.lax.scan(
            body, (states, key), None, length=num_steps)
        return states, finishes.sum(), turns.sum()

    return jax.jit(rollout, static_argnums=(1,))


# --------------------------------------------------------------------------- #
# fast on-device conservation check (jitted; replaces slow un-jitted sweeps)
# --------------------------------------------------------------------------- #
def make_conservation_check(env: EllibirEnv, num_steps: int):
    """A jitted batched rollout that returns (min, max) total cards over every lane and
    every step. Conservation (106) is an invariant of *every* reachable state, so the
    check is just `min == max == 106`. Runs entirely on-device - never iterate full games
    un-jitted on the host (that is ~1000x slower and starves the GPU's XLA compile)."""
    vinit = jax.vmap(env.init)
    vdeal = jax.vmap(env._deal)
    vtrans = jax.vmap(env._transition)
    vrefresh = env.batch_refresh
    vsample = jax.vmap(sample_action)
    MELD_SIZE_J = jnp.asarray(tables.MELD_SIZE_NP.astype(np.int32))

    def total_cards(states) -> jax.Array:           # [batch]
        b = states.hands.shape[0]
        hands = states.hands.sum(axis=(1, 2))
        ids = states.meld_ids.reshape(b, -1)
        valid = ids >= 0
        table = jnp.where(valid, MELD_SIZE_J[jnp.where(valid, ids, 0)], 0).sum(axis=1)
        pairs = getattr(states, "pair_count", None)
        pair_cards = pairs.sum(axis=1) * 2 if pairs is not None else 0
        return hands + (states.stock_top + 1) + states.discard_len + table + pair_cards

    def check(key, batch):
        states = vinit(jax.random.split(key, batch))

        def body(carry, _):
            states, key = carry
            key, rk, ak = jax.random.split(key, 3)
            actions = vsample(jax.random.split(ak, batch), states.legal_action_mask)
            states = vtrans(states, actions)
            tot = total_cards(states)
            states = reset_terminated(states, vdeal(jax.random.split(rk, batch)))
            states = vrefresh(states)
            return (states, key), (tot.min(), tot.max())

        _, (mins, maxs) = jax.lax.scan(body, (states, key), None, length=num_steps)
        return mins.min(), maxs.max()

    return jax.jit(check, static_argnums=(1,))


def benchmark(env: EllibirEnv, batch: int = 4096, num_steps: int = 300, seed: int = 0):
    rollout = make_rollout(env, num_steps)
    key = jax.random.PRNGKey(seed)

    t0 = time.perf_counter()
    states, finishes, turns = rollout(key, batch)
    jax.block_until_ready(states.score)
    compile_and_run = time.perf_counter() - t0

    t0 = time.perf_counter()
    states, finishes, turns = rollout(jax.random.PRNGKey(seed + 1), batch)
    jax.block_until_ready(states.score)
    run = time.perf_counter() - t0

    total_steps = batch * num_steps
    return {
        "batch": batch,
        "num_steps": num_steps,
        "hands_finished": int(finishes),
        "turns": int(turns),
        "compile_and_first_run_s": compile_and_run,
        "steady_run_s": run,
        "env_steps_per_s": total_steps / run,   # atomic actions / s
        "turns_per_s": int(turns) / run,        # player turns / s (a turn = a discard/finish)
        "hands_per_s": int(finishes) / run,     # complete hands / s
    }


def main(check_batch: int = 256, batches=(128, 256, 512, 1024, 2048)):
    print(f"JAX devices: {jax.devices()}  | meld types M = {tables.NUM_MELDS}", flush=True)
    env = EllibirEnv(num_players=3)

    print("\n[1] single-game validation (106 cards checked on the host after every step)", flush=True)
    final, steps = play_one(env, jax.random.PRNGKey(0))
    ftype = ["normal", "elden", "elden+joker", "tur"][int(final.finish_type)]
    fin = int(final.finisher)
    how = f"P{fin} went out ({ftype})" if fin >= 0 else "the stock ran out"
    print(f"    ended after {steps} steps: {how} | penalties {list(map(int, final.score))}", flush=True)

    print(f"\n[1b] batched conservation check (jitted; {check_batch} games x 300 steps)", flush=True)
    lo, hi = make_conservation_check(env, 300)(jax.random.PRNGKey(7), check_batch)
    lo, hi = int(lo), int(hi)
    print(f"    total cards across all games and steps: min {lo}, max {hi}  "
          f"-> {'OK (106)' if lo == hi == 106 else 'BROKEN!'}", flush=True)

    print("\n[2] batched random rollout (jit + vmap + scan); a 'turn' is a player's turn ending",
          flush=True)
    for b in batches:
        try:
            r = benchmark(env, batch=b, num_steps=300)
        except jax.errors.JaxRuntimeError as exc:
            if "RESOURCE_EXHAUSTED" not in str(exc):
                raise
            print(f"    batch {b:6d}: does not fit in device memory, stopping here", flush=True)
            break
        print(f"    batch {b:6d} x {r['num_steps']} steps | "
              f"{r['env_steps_per_s']:>11,.0f} env-steps/s | "
              f"{r['turns_per_s']:>11,.0f} turns/s | "
              f"{r['hands_per_s']:>9,.0f} hands/s | "
              f"compile {r['compile_and_first_run_s']:.1f}s, steady {r['steady_run_s']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
