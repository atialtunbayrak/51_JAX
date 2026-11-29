"""Checkpoints: params + optimizer state as a pickle of numpy pytrees.

Every save writes `{run}_step{NNNNNN}.pkl` plus a `{run}_latest.pkl` copy. Runs live in one
folder per table size: `JAX/checkpoints/3p/`, `JAX/checkpoints/4p/` (see `run_dir`).
"""

from __future__ import annotations

import glob
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np


ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "checkpoints"))


def run_dir(num_players: int = 3) -> str:
    """The checkpoint folder for one table size: JAX/checkpoints/<P>p."""
    return os.path.join(ROOT, f"{int(num_players)}p")


def base_obs_dim(params) -> int:
    """Size of the public observation a policy was trained on (it depends on the player count)."""
    return int(params["actor"]["trunk"][0][0].shape[0])


def _to_np(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


def _to_jax(tree):
    return jax.tree_util.tree_map(jnp.asarray, tree)


def save(ckpt_dir: str, run_name: str, step: int, params, opt_state=None,
         config: dict | None = None) -> str:
    os.makedirs(ckpt_dir, exist_ok=True)
    obj = {"step": int(step), "params": _to_np(params),
           "opt_state": _to_np(opt_state) if opt_state is not None else None,
           "config": config}
    path = os.path.join(ckpt_dir, f"{run_name}_step{step:06d}.pkl")
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    with open(os.path.join(ckpt_dir, f"{run_name}_latest.pkl"), "wb") as f:
        pickle.dump(obj, f)
    return path


def load(path: str):
    """Return (params, opt_state, step, config) with arrays back on device."""
    with open(path, "rb") as f:
        obj = pickle.load(f)
    params = _to_jax(obj["params"])
    opt_state = _to_jax(obj["opt_state"]) if obj.get("opt_state") is not None else None
    return params, opt_state, obj.get("step", 0), obj.get("config")


def load_params(path: str):
    return load(path)[0]


def latest(ckpt_dir: str, run_name: str) -> str | None:
    p = os.path.join(ckpt_dir, f"{run_name}_latest.pkl")
    if os.path.exists(p):
        return p
    steps = sorted(glob.glob(os.path.join(ckpt_dir, f"{run_name}_step*.pkl")))
    return steps[-1] if steps else None


def list_checkpoints(ckpt_dir: str, run_name: str) -> list[str]:
    return sorted(glob.glob(os.path.join(ckpt_dir, f"{run_name}_step*.pkl")))
