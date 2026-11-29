"""Where does the tally go? One network seat vs two heuristic (or network) seats, per hand outcome.

    python JAX/scripts/diag/loss_breakdown.py CKPT [--heur greedy-double | --opp REF.pkl] [--batch N] [--reps N]

Each finished hand is classified by who went out (A = the network seat, an opponent, nobody =
stock-out), the finish type (normal / elden / elden+joker / tur), whether the finisher was a
double, and whether A was still closed. Per class: share of hands, A's mean penalty, the mean
opponent penalty, and the class's contribution to the per-hand tally edge
(edge = mean opponent penalty - A's; > 0 = A gains match points). The contributions sum to the
total edge, so the biggest negative rows are where the points go.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.4")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import numpy as np                                             # noqa: E402
import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import network as net, checkpoint, baselines as bl   # noqa: E402


def make_run(env, num_steps, heur):
    vdeal, vref = jax.vmap(env._deal), env.batch_refresh
    vtr, vobs = jax.vmap(env._transition), jax.vmap(env.observe)
    vf = jax.vmap(net.forward, in_axes=(None, 0))
    vs = jax.vmap(net.sample)
    vh = jax.vmap(bl.HEURISTICS[heur]) if heur else None
    P = env.P

    def run(pa, pb, key, batch):
        key, ik, pk = jax.random.split(key, 3)
        st = vref(vdeal(jax.random.split(ik, batch)))
        a_seat = jax.random.randint(pk, (batch,), 0, P)
        z = jnp.zeros((batch,), bool)
        c0 = (st, key, z, jnp.zeros((batch, P)), jnp.full((batch,), -2, jnp.int32),
              jnp.zeros((batch,), jnp.int32), z, z)

        def body(c, _):
            s, key, rd, rp, rf, rft, rdbl, ropen = c
            actor, mask = s.current_player, s.legal_action_mask
            key, ka, kb = jax.random.split(key, 3)
            o = vobs(s, actor)
            la, _ = vf(pa, o)
            a_a = vs(jax.random.split(ka, batch), la, mask)
            if vh is not None:
                a_b = vh(s, mask)
            else:
                lb, _ = vf(pb, o)
                a_b = vs(jax.random.split(kb, batch), lb, mask)
            nxt = vtr(s, jnp.where(actor == a_seat, a_a, a_b))
            newly = nxt.terminated & ~rd
            ar = jnp.arange(batch)
            fin = jnp.maximum(nxt.finisher, 0)
            rp = jnp.where(newly[:, None], nxt.score, rp)
            rf = jnp.where(newly, nxt.finisher, rf)
            rft = jnp.where(newly, nxt.finish_type, rft)
            rdbl = jnp.where(newly, nxt.is_double[ar, fin] & (nxt.finisher >= 0), rdbl)
            ropen = jnp.where(newly, nxt.opened[ar, a_seat], ropen)
            return (vref(nxt), key, rd | nxt.terminated, rp, rf, rft, rdbl, ropen), None

        (_, _, rd, rp, rf, rft, rdbl, ropen), _ = jax.lax.scan(body, c0, None, length=num_steps)
        return rd, rp, rf, rft, rdbl, ropen, a_seat

    return jax.jit(run, static_argnums=(3,))


if __name__ == "__main__":
    args = sys.argv[1:]
    flag = lambda k, d: args[args.index(k) + 1] if k in args else d
    ck = args[0]
    heur = flag("--heur", None)
    ref = flag("--opp", None)
    batch, reps = int(flag("--batch", 2048)), int(flag("--reps", 2))
    env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
    pa = checkpoint.load_params(ck)
    pb = checkpoint.load_params(ref) if ref else pa
    if not heur and not ref:
        heur = "greedy-double"
    fn = make_run(env, 600, heur if not ref else None)
    rows = []
    for r in range(reps):
        out = [np.asarray(x) for x in fn(pa, pb, jax.random.PRNGKey(300 + r), batch)]
        rows.append(out)
    rd, rp, rf, rft, rdbl, ropen, seat = [np.concatenate([o[i] for o in rows]) for i in range(7)]
    keep = rd
    rp, rf, rft, rdbl, ropen, seat = rp[keep], rf[keep], rft[keep], rdbl[keep], ropen[keep], seat[keep]
    n = len(seat)
    ar = np.arange(n)
    a_pen = rp[ar, seat]
    o_pen = (rp.sum(1) - a_pen) / (env.P - 1)
    edge = o_pen - a_pen
    who = np.where(rf == seat, "A", np.where(rf >= 0, "opp", "stock-out"))
    ftn = np.array(["normal", "elden", "elden+joker", "tur"])[np.clip(rft, 0, 3)]
    lab = []
    for i in range(n):
        if who[i] == "stock-out":
            lab.append("stock-out")
            continue
        d = " double" if rdbl[i] else ""
        c = "" if who[i] == "A" else (" | A closed" if not ropen[i] else " | A open")
        lab.append(f"{who[i]:3s} {ftn[i]}{d}{c}")
    lab = np.array(lab)
    print(f"{os.path.basename(ck)} (1 seat) vs 2 x {heur or os.path.basename(ref)}: {n} hands | "
          f"edge {edge.mean():+.2f} +- {edge.std() / n ** 0.5:.2f} per hand | A pen {a_pen.mean():.1f}, "
          f"opp pen {o_pen.mean():.1f}")
    print(f"  {'class':34s} {'share':>6s} {'A pen':>7s} {'opp pen':>8s} {'edge contrib':>12s}")
    for c in sorted(set(lab), key=lambda c: (edge[lab == c].sum())):
        m = lab == c
        print(f"  {c:34s} {m.mean():6.3f} {a_pen[m].mean():7.1f} {o_pen[m].mean():8.1f} {edge[m].sum() / n:+12.2f}")
