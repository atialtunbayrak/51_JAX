"""Does the checkpoint play better sharper? Sampling temperature head-to-head.

    python JAX/scripts/research/temp_ev.py CKPT [--batch N] [--reps N] [--temps 1,0.5,0.25,0]
                                             [--opp REF.pkl]

Seat A plays the network at temperature T (0 = argmax), the two B seats the plain network
(T = 1, as in training and in the GUI) -- or REF.pkl with --opp. Equal = 0.333. Reports A's
per-hand win rate, mean penalty, finish rate and the tally edge (mean opponent penalty minus
A's, per hand; > 0 = A gains match points). Same seeds for every T.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.4")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import network as net, checkpoint        # noqa: E402
from ellibir_jax.train.evaluate import _record, _outcome        # noqa: E402


def make_temp_h2h(env, num_steps):
    vdeal, vref = jax.vmap(env._deal), env.batch_refresh
    vtr, vobs = jax.vmap(env._transition), jax.vmap(env.observe)
    vf = jax.vmap(net.forward, in_axes=(None, 0))
    vs = jax.vmap(net.sample)
    vg = jax.vmap(net.greedy)
    P = env.P

    def run(pa, pb, key, batch, temp):
        key, ik, pk = jax.random.split(key, 3)
        st = vref(vdeal(jax.random.split(ik, batch)))
        a_seat = jax.random.randint(pk, (batch,), 0, P)
        ar = jnp.arange(batch)
        c0 = (st, key, jnp.zeros((batch,), bool), jnp.zeros((batch, P)), jnp.full((batch,), -2, jnp.int32))

        def body(c, _):
            s, key, rd, rp, rf = c
            actor, mask = s.current_player, s.legal_action_mask
            key, ka, kb = jax.random.split(key, 3)
            o = vobs(s, actor)
            la, _ = vf(pa, o)
            lb, _ = vf(pb, o)
            a_a = jnp.where(temp > 0, vs(jax.random.split(ka, batch), la / jnp.maximum(temp, 1e-3), mask),
                            vg(la, mask))
            a_b = vs(jax.random.split(kb, batch), lb, mask)
            nxt = vtr(s, jnp.where(actor == a_seat, a_a, a_b))
            rd, rp, rf = _record(nxt, rd, rp, rf)
            return (vref(nxt), key, rd, rp, rf), None

        (_, _, rd, rp, rf), _ = jax.lax.scan(body, c0, None, length=num_steps)
        out = _outcome(rd, rp, rf, a_seat)
        c = rd.astype(jnp.float32)
        n = c.sum() + 1e-8
        e = (rp.sum(-1) - rp[ar, a_seat]) / (P - 1) - rp[ar, a_seat]
        out.update(edge=(e * c).sum() / n, edge_sq=(e ** 2 * c).sum() / n)
        return out

    return jax.jit(run, static_argnums=(3,))


if __name__ == "__main__":
    args = sys.argv[1:]
    flag = lambda k, d: args[args.index(k) + 1] if k in args else d
    ck = args[0]
    batch, reps = int(flag("--batch", 4096)), int(flag("--reps", 2))
    temps = [float(t) for t in flag("--temps", "1,0.75,0.5,0.25,0").split(",")]
    env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
    pa = checkpoint.load_params(ck)
    ref = flag("--opp", None)
    pb = checkpoint.load_params(ref) if ref else pa
    print(f"temperature head-to-head: A = {os.path.basename(ck)} at T, B x2 = "
          f"{os.path.basename(ref) if ref else 'same net'} at T=1; {reps} x {batch} hands (equal = 0.333)")
    fn = make_temp_h2h(env, 600)
    for T in temps:
        tot = {}
        for r in range(reps):
            m = {k: float(v) for k, v in fn(pa, pb, jax.random.PRNGKey(800 + r), batch, jnp.float32(T)).items()}
            for k, v in m.items():
                tot[k] = tot.get(k, 0.0) + v / reps
        se = (max(tot["edge_sq"] - tot["edge"] ** 2, 0.0) / (reps * batch)) ** 0.5
        print(f"  T={T:4.2f}: win {tot['win_rate']:.4f}  pen {tot['mean_pen0']:6.2f}  lostpen "
              f"{tot['loss_pen0']:6.2f}  fin {tot['finish_rate0']:.3f}  edge {tot['edge']:+6.2f} (+-{se:.2f})  "
              f"done {tot['completed_frac']:.3f}", flush=True)
