"""Finish-type + opening-style diagnostic: does the policy go ELDEN (open + go out in one
turn, x2) and does it make MELDS while opening for doubles (OPEN_PAIRS_MELD)?

    python JAX/scripts/diag/finish_diag.py [RUN_NAME | heuristic:NAME ...]
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax
import jax.numpy as jnp

from ellibir_jax.env import EllibirEnv
from ellibir_jax.action import PLAY_BASE, LAYOFF_BASE
from ellibir_jax.state import K
from ellibir_jax.train import network as net, checkpoint, baselines

env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
vdeal = jax.vmap(env._deal)
vrefresh = env.batch_refresh
vactor = jax.vmap(env._actor)
vobs = jax.vmap(env.observe)
vtrans = jax.vmap(env._transition)
vforward = jax.vmap(net.forward, in_axes=(None, 0))
vsample = jax.vmap(net.sample)


def make_run(act):
    """act(states, mask, key) -> [B] actions for the seats on turn."""
    def run(key, batch, num_steps):
        key, ik = jax.random.split(key)
        s = vdeal(jax.random.split(ik, batch))
        s = vrefresh(s)
        z = lambda: jnp.zeros((), jnp.float32)
        init = (s, key) + tuple(z() for _ in range(7))  # fin,elden,eldenjk,tur,nopen,popen,pmeld

        def body(carry, _):
            s, key, n_fin, n_eld, n_eldjk, n_tur, n_no, n_po, n_pm = carry
            key, k = jax.random.split(key)
            a = act(s, s.legal_action_mask, k)
            # a PLAY slot's features say what kind of laydown it is (opening? double route? melds?)
            is_play = (a >= PLAY_BASE) & (a < LAYOFF_BASE)
            f = s.cand_feat[jnp.arange(a.shape[0]), jnp.clip(a - PLAY_BASE, 0, s.cand_feat.shape[1] - 1)]
            opening, dbl, melds = f[:, K + 14] > 0.5, f[:, K + 15] > 0.5, f[:, K + 11] > 0.1
            n_no = n_no + (is_play & opening & ~dbl).sum()
            n_po = n_po + (is_play & opening & dbl & ~melds).sum()
            n_pm = n_pm + (is_play & opening & dbl & melds).sum()
            st = vtrans(s, a)
            done, fin, ft = st.terminated, st.finisher, st.finish_type
            isfin = done & (fin >= 0)
            n_fin = n_fin + isfin.sum()
            n_eld = n_eld + (isfin & (ft == 1)).sum()
            n_eldjk = n_eldjk + (isfin & (ft == 2)).sum()
            n_tur = n_tur + (isfin & (ft == 3)).sum()
            fresh = vdeal(jax.random.split(k, batch))
            s = jax.tree.map(lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), st, fresh)
            s = vrefresh(s)
            return (s, key, n_fin, n_eld, n_eldjk, n_tur, n_no, n_po, n_pm), None

        (s, key, n_fin, n_eld, n_eldjk, n_tur, n_no, n_po, n_pm), _ = jax.lax.scan(
            body, init, None, length=num_steps)
        f = jnp.maximum(n_fin, 1.0)
        return {"finishes": n_fin, "elden%": 100 * n_eld / f, "elden+jk%": 100 * n_eldjk / f,
                "tur%": 100 * n_tur / f, "normal%": 100 * (n_fin - n_eld - n_eldjk - n_tur) / f,
                "norm-open": n_no, "pairs-open": n_po, "pairs+meld-open": n_pm}
    return jax.jit(run, static_argnums=(1, 2))


for name in (sys.argv[1:] or [f"{env.P}p_main"]):
    if name.startswith("heuristic:"):
        fn = baselines.HEURISTICS[name.split(":", 1)[1]]
        act = (lambda fn: (lambda s, m, k: jax.vmap(fn)(s, m)))(fn)
    else:
        params = checkpoint.load_params(checkpoint.latest(checkpoint.run_dir(env.P), name))
        act = (lambda p: (lambda s, m, k: vsample(
            jax.random.split(k, s.hands.shape[0]),
            vforward(p, vobs(s, s.current_player))[0], m)))(params)
    m = {k: float(v) for k, v in make_run(act)(jax.random.PRNGKey(0), 4096, 400).items()}
    print(f"{name:24} | {int(m['finishes'])} fin | normal {m['normal%']:.0f}%  elden {m['elden%']:.0f}%  "
          f"elden+jk {m['elden+jk%']:.0f}%  tur {m['tur%']:.0f}% | opens: norm {int(m['norm-open'])} "
          f"pairs {int(m['pairs-open'])} pairs+meld {int(m['pairs+meld-open'])}")
