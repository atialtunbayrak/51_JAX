"""ellibir_jax: the card game 51 (Elli Bir) as a vectorized JAX environment.

The whole game is a pure function over fixed-shape arrays, so `init`, `step` and
`legal_action_mask` work under `jax.jit` and `jax.vmap`, and thousands of games run at once.

Modules: `state.py` (the State pytree), `action.py` (action layout), `tables.py` (precomputed
meld tables), `candidates.py` and `goout.py` (laydown options and the exact go-out search),
`jokers.py`, `env.py` (EllibirEnv), `observation.py`, `wrappers/` (auto-reset), `train/` (PPO).
"""

from . import tables
from .action import NUM_ACTIONS
from .state import State
from .env import (
    EllibirEnv,
    init,
    step,
    legal_action_mask,
    observe,
)
from .observation import observe as observe_fn
from .wrappers import reset_terminated, make_auto_reset_step

__all__ = [
    "EllibirEnv",
    "State",
    "init",
    "step",
    "legal_action_mask",
    "observe",
    "observe_fn",
    "reset_terminated",
    "make_auto_reset_step",
    "NUM_ACTIONS",
]
