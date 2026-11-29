"""Does always opening leave elden points on the table? (paired head-to-head)

    python JAX/scripts/research/wait_ev.py CKPT [--batch N] [--reps N] [--variants L:S,L:S,...]

Seat A plays the network but stays closed (opening laydowns masked, go-outs kept) while its best
opening would leave <= L cards and the stock holds >= S cards; the other seats play the plain
network. A result above the fair share means waiting is worth more than opening there.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.4")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.action import PLAY_BASE, LAYOFF_BASE           # noqa: E402
from ellibir_jax.state import K                                 # noqa: E402
from ellibir_jax.train import network as net, checkpoint        # noqa: E402
from ellibir_jax.train.evaluate import _record, _outcome        # noqa: E402


def make_wait_h2h(env, num_steps):
    vdeal, vref = jax.vmap(env._deal), env.batch_refresh
    vtr, vobs = jax.vmap(env._transition), jax.vmap(env.observe)
    vf = jax.vmap(net.forward, in_axes=(None, 0))
    vs = jax.vmap(net.sample)
    P = env.P

    def run(params, key, batch, L, S):
        key, ik, pk = jax.random.split(key, 3)
        st = vref(vdeal(jax.random.split(ik, batch)))
        a_seat = jax.random.randint(pk, (batch,), 0, P)
        ar = jnp.arange(batch)
        z = jnp.zeros((batch,))
        c0 = (st, key, jnp.zeros((batch,), bool), jnp.zeros((batch, P)), jnp.full((batch,), -2, jnp.int32),
              jnp.zeros((batch,), jnp.int32), z, jnp.zeros((batch, P), bool))

        def body(c, _):
            s, key, rd, rp, rf, rft, waits, ropen = c
            actor, mask = s.current_player, s.legal_action_mask
            key, ka, kb = jax.random.split(key, 3)
            logits, _ = vf(params, vobs(s, actor))
            play_m = mask[:, PLAY_BASE:LAYOFF_BASE]
            go = s.cand_feat[:, :, K + 4] > 0.5
            left = jnp.round(s.cand_feat[:, :, K + 3] * 15.0)
            closed = ~s.opened[ar, actor] & ~s.is_double[ar, actor]
            pending = s.took_discard & ~s.placed_this_turn
            offer = (play_m & ~go).any(-1) & ~(play_m & go).any(-1)
            near = jnp.where(play_m & ~go, left, 99.0).min(-1) <= L
            cond = ((actor == a_seat) & closed & offer & near & (s.stock_top + 1 >= S) & ~pending
                    & ~s.terminated)
            mask_a = mask.at[:, PLAY_BASE:LAYOFF_BASE].set(play_m & ~cond[:, None])
            okm = mask_a.any(-1)
            cond = cond & okm
            mask_a = jnp.where(okm[:, None], mask_a, mask)
            a_a = vs(jax.random.split(ka, batch), logits, mask_a)
            a_b = vs(jax.random.split(kb, batch), logits, mask)
            nxt = vtr(s, jnp.where(actor == a_seat, a_a, a_b))
            newly = nxt.terminated & ~rd
            rft = jnp.where(newly, nxt.finish_type, rft)
            ropen = jnp.where(newly[:, None], nxt.opened, ropen)
            waits = waits + (cond & ~rd)
            rd, rp, rf = _record(nxt, rd, rp, rf)
            return (vref(nxt), key, rd, rp, rf, rft, waits, ropen), None

        (_, _, rd, rp, rf, rft, waits, ropen), _ = jax.lax.scan(body, c0, None, length=num_steps)
        out = _outcome(rd, rp, rf, a_seat)
        c = rd.astype(jnp.float32)
        n = c.sum() + 1e-8
        mine = rf == a_seat
        out.update(
            elden=((mine & (rft >= 1) & (rft <= 2)) * c).sum() / n,
            joker=((mine & (rft == 2)) * c).sum() / n,
            waits=(waits * c).sum() / n,
            caught_closed=((~ropen[ar, a_seat] & (rf >= 0) & ~mine) * c).sum() / n,
            inflicted=(((rf == a_seat) * (rp.sum(-1) - rp[ar, a_seat])) * c).sum() / n / (P - 1),
            # tally edge per hand: mean opponent penalty minus A's (> 0 = A gains match ground)
            edge=(((rp.sum(-1) - rp[ar, a_seat]) / (P - 1) - rp[ar, a_seat]) * c).sum() / n,
            edge_sq=(((rp.sum(-1) - rp[ar, a_seat]) / (P - 1) - rp[ar, a_seat]) ** 2 * c).sum() / n)
        return out

    return jax.jit(run, static_argnums=(2,))          # L, S traced: one compile for all


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    flag = lambda k, d: args[args.index(k) + 1] if k in args else d
    ck = args[0]
    batch, reps = int(flag("--batch", 4096)), int(flag("--reps", 2))
    variants = [tuple(int(x) for x in v.split(":")) for v in flag("--variants", "0:99,99:55,99:48,99:40,5:48,4:40,3:40,3:25,2:25,2:10").split(",")]
    env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
    params = checkpoint.load_params(ck)
    print(f"wait-for-elden overlay vs plain {os.path.basename(ck)}: {reps} x {batch} hands each "
          "(L = max cards left after the opening, S = min stock; 0:99 = no overlay)")
    fn = make_wait_h2h(env, 600)
    for L, S in variants:
        tot = {}
        for r in range(reps):
            m = {k: float(v) for k, v in fn(params, jax.random.PRNGKey(700 + r), batch, jnp.float32(L), jnp.int32(S)).items()}
            for k, v in m.items():
                tot[k] = tot.get(k, 0.0) + v / reps
        print(f"  L<={L} S>={S:2d}: win {tot['win_rate']:.4f}  pen {tot['mean_pen0']:6.2f}  "
              f"lostpen {tot['loss_pen0']:6.2f}  fin {tot['finish_rate0']:.3f}  elden {tot['elden']:.4f}  "
              f"joker {tot['joker']:.4f}  inflicted {tot['inflicted']:6.2f}  waits {tot['waits']:.3f}  "
              f"caught_closed {tot['caught_closed']:.3f}  edge {tot['edge']:+6.2f} "
              f"(+-{(max(tot['edge_sq'] - tot['edge'] ** 2, 0.0) / (reps * batch)) ** 0.5:.2f})  "
              f"done {tot['completed_frac']:.3f}", flush=True)
