"""Weighted average of checkpoints from one run (weight interpolation).

    python JAX/scripts/research/soup.py OUT.pkl A.pkl:wA B.pkl:wB [C.pkl:wC ...]

Weights are normalized to sum to 1. Params only (no optimizer state); runs on CPU.
"""
import pickle
import sys

import numpy as np


def load(p):
    with open(p, "rb") as f:
        return pickle.load(f)["params"]


def tree_map(fn, *trees):
    t0 = trees[0]
    if isinstance(t0, dict):
        return {k: tree_map(fn, *(t[k] for t in trees)) for k in t0}
    if isinstance(t0, (list, tuple)):
        return type(t0)(tree_map(fn, *x) for x in zip(*trees))
    return fn(*trees)


out, specs = sys.argv[1], sys.argv[2:]
paths = [s.rsplit(":", 1)[0] for s in specs]
w = np.array([float(s.rsplit(":", 1)[1]) for s in specs])
w = w / w.sum()
trees = [load(p) for p in paths]
soup = tree_map(lambda *xs: sum(wi * np.asarray(x, np.float64) for wi, x in zip(w, xs)).astype(np.asarray(xs[0]).dtype),
                *trees)
with open(out, "wb") as f:
    pickle.dump({"step": 0, "params": soup, "opt_state": None,
                 "config": {"soup": list(zip(paths, w.tolist()))}}, f)
print(f"{out}: " + " + ".join(f"{wi:.2f} x {p}" for p, wi in zip(paths, w)))
