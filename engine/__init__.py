"""Plain-Python implementation of 51 (Elli Bir).

A readable state machine, used by the web GUI's rules sandbox and to build the JAX meld tables.

    from engine.game import GameEngine
    from engine.agents import RandomAgent
"""

from .cards import Card, Suit, Rank, build_full_deck
from .game import GameEngine
from .state import GameState, PlayerState

__all__ = [
    "Card",
    "Suit",
    "Rank",
    "build_full_deck",
    "GameEngine",
    "GameState",
    "PlayerState",
]
