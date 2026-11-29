"""Seat-randomized win-rate of a checkpoint vs each hard-coded heuristic + the overall average.

    python JAX/scripts/eval/eval_heuristics.py [RUN_NAME] [--batch N] [--steps N]

The policy plays one seat (randomized per game), the other two seats play the heuristic; a win
is the policy seat holding the strictly-lowest penalty (ties shared). Reports per-heuristic
win-rate (over completed games) + the average across all heuristics.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.4")

import jax
import jax.numpy as jnp

from ellibir_jax.env import EllibirEnv
from ellibir_jax.train import network as net, checkpoint, baselines, match as matchmod

env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
P = env.P
vdeal = jax.vmap(env._deal)
vrefresh = env.batch_refresh
vactor = jax.vmap(env._actor)
vobs = jax.vmap(env.observe)
vtrans = jax.vmap(env._transition)
vforward = jax.vmap(net.forward, in_axes=(None, 0))
vsample = jax.vmap(net.sample)


def make_vs(heur_fn, n_steps):
    vheur = jax.vmap(heur_fn)

    def run(params, key, batch):
        key, ik, ps = jax.random.split(key, 3)
        s = vdeal(jax.random.split(ik, batch))
        s = vrefresh(s)
        pol = jax.random.randint(ps, (batch,), 0, P)
        rd = jnp.zeros((batch,), bool)
        rp = jnp.zeros((batch, P))

        def body(carry, _):
            s, key, rd, rp = carry
            actor, mask = s.current_player, s.legal_action_mask
            key, pk = jax.random.split(key)
            a_pol = vsample(jax.random.split(pk, batch), vforward(params, vobs(s, actor))[0], mask)
            a = jnp.where(actor == pol, a_pol, vheur(s, mask))
            st = vtrans(s, a)
            newly = st.terminated & (~rd)
            rp = jnp.where(newly[:, None], st.score, rp)
            rd = rd | st.terminated
            s = vrefresh(st)
            return (s, key, rd, rp), None

        (s, key, rd, rp), _ = jax.lax.scan(body, (s, key, rd, rp), None, length=n_steps)
        pp = rp[jnp.arange(batch), pol]
        mn = rp.min(1)
        win = (pp == mn) / (rp == mn[:, None]).sum(1)
        c = rd.astype(jnp.float32)
        n = c.sum() + 1e-8
        return (win * c).sum() / n, rd.mean()

    return jax.jit(run, static_argnums=(2,))


def make_match_vs(heur_fn, n_steps, n_rounds=11):
    """11-hand MATCH win-rate: scores accumulate over `n_rounds` hands, lowest total wins
    Each lane plays hands back-to-back (re-deal after each); a lane freezes once
    it has played n_rounds. The policy keeps one (randomized) seat across the whole match.
    The running tally is written into each hand's state, so the observation carries it."""
    vheur = jax.vmap(heur_fn)

    def pick(a, b, cond):
        return jax.tree.map(lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)

    def run(params, key, batch):
        key, ik, ps = jax.random.split(key, 3)
        s = vdeal(jax.random.split(ik, batch))
        s = vrefresh(s)
        pol = jax.random.randint(ps, (batch,), 0, P)
        cum = jnp.zeros((batch, P))
        hd = jnp.zeros((batch,), jnp.int32)

        def body(carry, _):
            s, key, cum, hd = carry
            active = hd < n_rounds
            actor, mask = s.current_player, s.legal_action_mask
            key, pk, dk = jax.random.split(key, 3)
            obs = vobs(s, actor)
            a_pol = vsample(jax.random.split(pk, batch), vforward(params, obs)[0], mask)
            a = jnp.where(actor == pol, a_pol, vheur(s, mask))
            st = vtrans(s, a)
            hand_done = st.terminated & active
            cum = cum + jnp.where(hand_done[:, None], st.score, 0.0)
            hd = hd + hand_done.astype(jnp.int32)
            fresh = vdeal(jax.random.split(dk, batch))               # next hand for finished lanes
            fresh = matchmod.with_match(fresh, cum, hd, n_rounds)       # the tally, for the observation
            s_raw = pick(pick(fresh, st, hand_done), s, active)      # re-deal done hands; freeze done matches
            s_new = vrefresh(s_raw)
            return (s_new, key, cum, hd), None

        (s, key, cum, hd), _ = jax.lax.scan(body, (s, key, cum, hd), None, length=n_steps)
        done = hd >= n_rounds
        pp = cum[jnp.arange(batch), pol]
        mn = cum.min(1)
        win = (pp == mn) / (cum == mn[:, None]).sum(1)
        c = done.astype(jnp.float32)
        return (win * c).sum() / (c.sum() + 1e-8), done.mean()

    return jax.jit(run, static_argnums=(2,))


def main():
    args = sys.argv[1:]
    run = next((a for a in args if not a.startswith("--")), f"{env.P}p_main")
    match = "--match" in args
    batch = int(args[args.index("--batch") + 1]) if "--batch" in args else (128 if match else 512)
    steps = int(args[args.index("--steps") + 1]) if "--steps" in args else (1600 if match else 400)
    params = checkpoint.load_params(checkpoint.latest(checkpoint.run_dir(env.P), run))
    mk = (lambda fn: make_match_vs(fn, steps)) if match else (lambda fn: make_vs(fn, steps))
    label = "11-hand MATCH" if match else "single hand"
    print(f"{run} vs heuristics ({batch} {'matches' if match else 'games'} each, seat-randomized, {label}):")
    wins = []
    for i, (name, fn) in enumerate(baselines.HEURISTICS.items()):
        w, comp = (float(x) for x in mk(fn)(params, jax.random.PRNGKey(i), batch))
        wins.append(w)
        print(f"  vs {name:22} win {w:.3f}  (completed {comp:.2f})")
    print(f"  {'OVERALL (avg of 5)':25} win {sum(wins)/len(wins):.3f}   [equal-skill baseline = 0.333]")


if __name__ == "__main__":
    main()
