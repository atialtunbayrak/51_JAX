"""Re-evaluate specific step checkpoints of a run vs all heuristics (more games = low noise),
to pick the best one reliably (the in-training evaluation uses fewer games and is noisy).

    python JAX/scripts/eval/pick_best.py RUN iter1 iter2 ... [--batch N] [--steps N]
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax
import jax.numpy as jnp

from ellibir_jax.train import checkpoint, baselines
from eval_heuristics import env, make_vs

run = sys.argv[1]
_rest = sys.argv[2:]
_cut = next((i for i, a in enumerate(_rest) if a.startswith("--")), len(_rest))
iters = [int(a) for a in _rest[:_cut]]            # iters are the args before the first --flag
batch = int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else 2048
steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 500

heurs = list(baselines.HEURISTICS.items())
evals = [(name, make_vs(fn, steps)) for name, fn in heurs]   # compiled once, reused per ckpt

print(f"{run}: re-eval {len(iters)} checkpoints vs {len(heurs)} heuristics, {batch} games each, {steps} steps")
print(f"{'iter':>6} " + " ".join(f"{n.split('-')[0][:6]:>7}" for n, _ in heurs) + f" {'OVERALL':>8}")
best = (-1.0, None)
for it in iters:
    params = checkpoint.load_params(os.path.join(checkpoint.run_dir(env.P), f"{run}_step{it:06d}.pkl"))
    ws = []
    for i, (_, ev) in enumerate(evals):
        w, _comp = (float(x) for x in ev(params, jax.random.PRNGKey(1000 + i), batch))
        ws.append(w)
    ov = sum(ws) / len(ws)
    print(f"{it:6d} " + " ".join(f"{w:7.3f}" for w in ws) + f" {ov:8.3f}")
    if ov > best[0]:
        best = (ov, it)
print(f"\nBEST overall: iter {best[1]}  ({best[0]:.3f})   [equal-skill = 0.333]")
