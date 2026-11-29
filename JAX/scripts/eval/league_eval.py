"""Mixed-table league: every 11-hand match seats P different agents drawn at random from a pool
(nets and heuristic bots), seats and dealer randomized. One run scores every agent in the pool.

    python JAX/scripts/eval/league_eval.py NAME=CKPT.pkl [NAME=CKPT.pkl ...] [--heur]
                                            [--batch N] [--reps N] [--steps N]

`--heur` adds the 5 heuristic bots to the pool. `--repl` draws each seat independently (self-copies
possible); default is P distinct agents (NUM_PLAYERS=4 in the environment: 4-player tables, default 3).
Fair share = 1/P match wins, placement 0.
Also prints each net's match win rate split by how many heuristic bots sat at its table.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.3")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402
import numpy as np                                             # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import checkpoint, network as net, baselines as bl   # noqa: E402
from ellibir_jax.train.match import with_match, _placement      # noqa: E402

argv = sys.argv[1:]
flag = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
batch, reps, steps = int(flag("--batch", 1024)), int(flag("--reps", 4)), int(flag("--steps", 1600))
nets = [a.split("=", 1) for a in argv if "=" in a and not a.startswith("--")]
names = [n for n, _ in nets]
params = [checkpoint.load_params(p) for _, p in nets]
heur = list(bl.HEURISTICS.items()) if "--heur" in argv else []
names += [n for n, _ in heur]
NN, A = len(nets), len(names)
is_heur = np.array([0] * NN + [1] * len(heur))
REPL = "--repl" in argv

env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
P, R = env.P, 11
vdeal, vref = jax.vmap(env._deal), env.batch_refresh
vtr, vobs = jax.vmap(env._transition), jax.vmap(env.observe)
vf = jax.vmap(net.forward, in_axes=(None, 0))
vs = jax.vmap(net.sample)
vh = [jax.vmap(h) for _, h in heur]


def _pick(a, b, cond):
    return jax.tree.map(lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)


@jax.jit
def run(ps, key):
    key, ik, tk, dk = jax.random.split(key, 4)
    if REPL:   # seats drawn independently: an agent can meet copies of itself
        tab = jax.random.randint(tk, (batch, P), 0, A)
    else:
        tab = jax.vmap(lambda k: jax.random.permutation(k, A)[:P])(jax.random.split(tk, batch))  # [B,P]
    dealer = jax.random.randint(dk, (batch,), 0, P)
    ms, hidx = jnp.zeros((batch, P)), jnp.zeros((batch,), jnp.int32)
    st = vref(with_match(vdeal(jax.random.split(ik, batch), dealer), ms, hidx, R))
    ar = jnp.arange(batch)

    def body(c, _):
        st, key, ms, hidx, dealer = c
        mask = st.legal_action_mask
        obs = vobs(st, st.current_player)
        key, rk, *ks = jax.random.split(key, 2 + NN)
        acts = [vs(jax.random.split(k, batch), vf(p, obs)[0], mask) for p, k in zip(ps, ks)]
        acts += [h(st, mask) for h in vh]
        a = jnp.stack(acts)[tab[ar, st.current_player], ar]
        nxt = vtr(st, a)
        done, live = nxt.terminated, hidx < R
        ms_n = ms + jnp.where((done & live)[:, None], nxt.score, 0.0)
        hidx_n = hidx + (done & live).astype(jnp.int32)
        dealer_n = jnp.where(done, (dealer + 1) % P, dealer)
        fresh = with_match(vdeal(jax.random.split(rk, batch), dealer_n), ms_n, jnp.minimum(hidx_n, R - 1), R)
        return (vref(_pick(fresh, nxt, done)), key, ms_n, hidx_n, dealer_n), None

    (_, _, ms, hidx, _), _ = jax.lax.scan(body, (st, key, ms, hidx, dealer), None, length=steps)
    is_min = ms == ms.min(axis=1)[:, None]
    win = is_min / is_min.sum(axis=1, keepdims=True)
    return tab, win, _placement(ms), ms, hidx >= R


rows = []
for r in range(reps):
    out = [np.asarray(x) for x in run(params, jax.random.PRNGKey(4242 + r))]
    rows.append(out)
tab, win, place, ms, done = (np.concatenate([o[i] for o in rows]) for i in range(5))
tab, win, place, ms = tab[done], win[done], place[done], ms[done]
nh = is_heur[tab].sum(1)                                         # heuristic bots per table
print(f"mixed-table league: {len(tab)} completed 11-hand matches ({done.mean():.3f} completed), "
      f"{'seats drawn independently' if REPL else f'{P} distinct agents per table'}, fair share {1 / P:.3f}")
print(f"  {'agent':28s} {'matches':>7s} {'match_win':>9s} {'+-':>5s} {'placement':>9s} {'mean total':>10s}")
order = []
for i, n in enumerate(names):
    m = tab == i
    w, pl, t = win[m], place[m], ms[m]
    order.append((w.mean(), i, len(w), w.std() / np.sqrt(len(w)), pl.mean(), t.mean()))
for w, i, k, se, pl, t in sorted(order, reverse=True):
    print(f"  {names[i]:28s} {k:7d} {w:9.3f} {se:5.3f} {pl:+9.3f} {t:10.1f}")
if heur:
    print("  nets' match win by number of heuristic bots at the table (0 = nets only):")
    for i in range(NN):
        m = tab == i
        parts = []
        for h in range(P):
            sel = m & (nh == h)[:, None]
            if sel.any():
                parts.append(f"{h}: {win[sel].mean():.3f} (n={sel.sum()})")
        print(f"    {names[i]:26s} " + "   ".join(parts))

# each net's match win by the exact pair of opponents it faced (per seat it held)
print("  nets' match win by who else sat at the table (opponents sorted; 'bot' = any heuristic):")
lab = lambda j: names[j] if j < NN else "bot"
for i in range(NN):
    res = {}
    for b, s_ in zip(*np.nonzero(tab == i)):
        others = tuple(sorted(lab(j) for k, j in enumerate(tab[b]) if k != s_))
        res.setdefault(others, []).append(win[b, s_])
    print(f"    {names[i]}:")
    for o, v in sorted(res.items(), key=lambda kv: (sum(x == "bot" for x in kv[0]), kv[0])):
        if len(v) >= 30:
            print(f"      vs {' + '.join(o):40s} {np.mean(v):.3f}  +-{np.std(v) / np.sqrt(len(v)):.3f}  (n={len(v)})")
