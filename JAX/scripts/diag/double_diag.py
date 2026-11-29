"""Double-play quality diagnostic: load a checkpoint, self-play on NORMAL deals, and measure
whether the policy's doubles are *backed* (pair material when it declares) and *profitable*
(it actually finishes via a double) - vs garbage doubling that just eats x2 penalties.

    python JAX/scripts/diag/double_diag.py RUN_NAME [RUN_NAME2 ...]
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax
import jax.numpy as jnp

from ellibir_jax.env import EllibirEnv, _max_pairs, JOKER
from ellibir_jax.action import (A_DECLARE_DOUBLE, A_BLOCK, A_COUNTER,
                                 PLAY_BASE, LAYOFF_BASE, DISCARD_BASE)
from ellibir_jax.train import network as net, checkpoint

env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
P = env.P
vdeal = jax.vmap(env._deal)
vrefresh = env.batch_refresh
vactor = jax.vmap(env._actor)
vobs = jax.vmap(env.observe)
vtrans = jax.vmap(env._transition)
vforward = jax.vmap(net.forward, in_axes=(None, 0))
vsample = jax.vmap(net.sample)
vmaxpairs = jax.vmap(lambda h: _max_pairs(h)[0])


def run(params, key, batch, num_steps):
    key, ik = jax.random.split(key)
    s = vdeal(jax.random.split(ik, batch))
    s = vrefresh(s)
    arangeB = jnp.arange(batch)
    zeros = lambda: jnp.zeros((), jnp.float32)
    init = (s, key) + tuple(zeros() for _ in range(8))   # done,decl,pmat,popen,dblfin,anydbl,layoff,jokcaught

    def body(carry, _):
        s, key, n_done, n_decl, s_pmat, n_popen, n_dblfin, n_anydbl, n_layoff, n_jokc = carry
        actor, mask = s.current_player, s.legal_action_mask
        key, pk = jax.random.split(key)
        logits, _ = vforward(params, vobs(s, actor))
        a = vsample(jax.random.split(pk, batch), logits, mask)
        is_decl = (a == A_DECLARE_DOUBLE) | (a == A_BLOCK) | (a == A_COUNTER)
        is_popen = (a >= PLAY_BASE) & (a < LAYOFF_BASE) & s.is_double[arangeB, actor]   # a double's laydown
        is_layoff = (a >= LAYOFF_BASE) & (a < DISCARD_BASE)
        pmat = vmaxpairs(s.hands[arangeB, actor])              # pair material of the acting seat
        n_decl = n_decl + is_decl.sum()
        s_pmat = s_pmat + jnp.where(is_decl, pmat, 0.0).sum()   # only over declare events
        n_popen = n_popen + is_popen.sum()
        n_layoff = n_layoff + is_layoff.sum()

        st = vtrans(s, a)
        done = st.terminated
        fin = st.finisher
        fin_is_dbl = (fin >= 0) & st.is_double[arangeB, jnp.maximum(fin, 0)]
        any_dbl = st.is_double.any(-1)
        n_done = n_done + done.sum()
        n_dblfin = n_dblfin + (done & fin_is_dbl).sum()
        n_anydbl = n_anydbl + (done & any_dbl).sum()
        n_jokc = n_jokc + (done * st.hands[:, :, JOKER].sum(-1)).sum()   # jokers caught at hand end

        # auto-reset finished lanes so the window keeps producing fresh hands
        fresh = vdeal(jax.random.split(key, batch))
        s = jax.tree.map(lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), st, fresh)
        s = vrefresh(s)
        return (s, key, n_done, n_decl, s_pmat, n_popen, n_dblfin, n_anydbl, n_layoff, n_jokc), None

    (s, key, n_done, n_decl, s_pmat, n_popen, n_dblfin, n_anydbl, n_layoff, n_jokc), _ = jax.lax.scan(
        body, init, None, length=num_steps)
    nd = jnp.maximum(n_done, 1.0)
    return {
        "hands": n_done,
        "layoffs/hand": n_layoff / nd,
        "jokers-caught/hand": n_jokc / nd,
        "declare/hand": n_decl / nd,
        "pairmat@declare": s_pmat / jnp.maximum(n_decl, 1.0),
        "pairs-open/hand": n_popen / nd,
        "double-finish-rate": n_dblfin / nd,
        "hands-w/-double": n_anydbl / nd,
    }


run_j = jax.jit(run, static_argnums=(2, 3))
for name in (sys.argv[1:] or [f"{env.P}p_main"]):
    path = checkpoint.latest(checkpoint.run_dir(env.P), name)
    params = checkpoint.load_params(path)
    m = {k: float(v) for k, v in run_j(params, jax.random.PRNGKey(0), 4096, 400).items()}
    print(f"{name:12} | layoffs/hand {m['layoffs/hand']:.2f} | jokers-caught/hand {m['jokers-caught/hand']:.3f}"
          f" | declare/hand {m['declare/hand']:.2f} | pairmat@decl {m['pairmat@declare']:.2f}"
          f" | double-finish {m['double-finish-rate']:.3f} | hands-w/double {m['hands-w/-double']:.3f}"
          f"  ({int(m['hands'])} hands)")
