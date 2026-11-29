"""Agent interface and a RandomAgent.

An agent is anything that picks one of the legal actions: `agent.choose(state, legal_actions)`.
`observation(state, seat)` returns the public view a seat is entitled to.
"""

from __future__ import annotations

import random

from .action import Action
from .state import GameState


class Agent:
    """Base agent. Subclass and implement `choose`."""

    def choose(self, state: GameState, legal: list[Action]) -> Action:
        raise NotImplementedError

    # convenience: drive whoever is currently on the clock
    def act(self, state: GameState, engine) -> Action:
        legal = engine.legal_actions(state)
        action = self.choose(state, legal)
        engine.apply(state, action)
        return action


class RandomAgent(Agent):
    """Picks a uniformly random legal action. Useful for smoke-testing the engine.

    It gently nudges toward terminating play (prefers a `discard`/finish when one
    is offered some of the time) so random self-play hands don't wander forever;
    set `discard_bias=0.0` for pure-uniform behaviour.
    """

    def __init__(self, seed: int = 0, discard_bias: float = 0.4):
        self.rng = random.Random(seed)
        self.discard_bias = discard_bias

    def choose(self, state: GameState, legal: list[Action]) -> Action:
        if not legal:
            raise ValueError("no legal actions to choose from")
        # Every action now makes monotone progress (one-shot opens, lays, draws),
        # so play always terminates; the discard bias just keeps turns short.
        if self.discard_bias > 0.0:
            enders = [a for a in legal if a.kind == "discard"]
            if enders and self.rng.random() < self.discard_bias:
                return self.rng.choice(enders)
        return self.rng.choice(legal)


def observation(state: GameState, seat: int) -> dict:
    """The public view `seat` is entitled to (hidden opponent hands masked)."""
    obs = state.to_dict(reveal_all=False)
    obs["players"][seat]["hand"] = [c.to_dict() for c in sorted(state.players[seat].hand)]
    obs["you"] = seat
    return obs
