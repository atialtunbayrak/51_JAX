"""Auto-reset: swap a fresh deal into every lane whose hand just ended.

The env stores the legal mask in the state, so the reset happens after the step:

    action = sample(state.legal_action_mask)
    state2 = env.step(state, action)          # read state2.terminated / state2.rewards here
    state  = reset_terminated(state2, env.init(reset_key))
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def reset_terminated(states, fresh):
    """Return `states` with terminated lanes replaced by `fresh` deals.

    Works for a single state or a batched (vmapped) pytree - the per-lane `terminated`
    flag is broadcast to each leaf's trailing dims.
    """
    term = states.terminated

    def pick(f, s):
        cond = jnp.reshape(term, term.shape + (1,) * (s.ndim - term.ndim))
        return jnp.where(cond, f, s)

    return jax.tree_util.tree_map(pick, fresh, states)


def make_auto_reset_step(env):
    """A single-state `step(state, action, reset_key) -> next_state` that re-deals on
    termination. The returned state is the fresh deal when the hand just ended (its
    `rewards`/`terminated` having been set by the underlying step are overwritten by the
    fresh deal's, so capture them from the un-wrapped step if you need the learning
    signal - or use the explicit ordering shown in this module's docstring)."""

    def step(state, action, reset_key):
        stepped = env.step(state, action)
        fresh = env.init(reset_key)
        return reset_terminated(stepped, fresh)

    return step
