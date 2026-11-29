"""Random self-play harness: a smoke test for the engine.

Run from the repo root:
    python -m engine.selfplay
It plays many random hands across 2-4 players, asserting the 106-card invariant
every step and that hands terminate, and prints a summary of finish types.
"""

from __future__ import annotations

import sys
from collections import Counter

from .agents import RandomAgent
from .game import GameEngine


def check_seat_cards(state, laid_off: Counter, laid_onto: Counter) -> None:
    """The per-seat card rule: hand + own melds + own pairs + cards laid off onto any meld
    (minus cards others laid onto mine) == 14 -- or 15 for the seat on the clock in its
    table phase (drawn/taken but not yet discarded). Anything else means a seat drew or lost
    a card it shouldn't have."""
    for seat, p in enumerate(state.players):
        owned = (len(p.hand) + sum(len(m.cards) for m in p.melds) + 2 * len(p.pairs)
                 + laid_off[seat] - laid_onto[seat])
        on_clock = (not state.over and seat == state.to_act and state.phase == "table"
                    and state.contest_stage == 0)
        want = 15 if on_clock else 14
        assert owned == want, f"P{seat} owns {owned} cards, expected {want}"


def play_one_hand(num_players: int, seed: int, max_steps: int = 5000) -> dict:
    state = GameEngine.new_hand(num_players, dealer=seed % num_players,
                                hand_number=0, seed=seed)
    agent = RandomAgent(seed=seed)
    laid_off, laid_onto = Counter(), Counter()
    steps = 0
    while not state.over and steps < max_steps:
        legal = GameEngine.legal_actions(state)
        if not legal:
            raise AssertionError(
                f"no legal actions but hand not over "
                f"(seat {state.actor()}, phase {state.phase}, stock {len(state.stock)})"
            )
        action = agent.choose(state, legal)
        seat, n_before = state.to_act, len(state.players[state.to_act].hand)
        GameEngine.apply(state, action)
        # a joker swap is an exchange (the card in, the table joker out): it moves no card count
        if action.kind == "lay_off" and len(state.players[seat].hand) < n_before:
            laid_off[seat] += 1
            laid_onto[action.target_player] += 1
        state.check_invariant()
        check_seat_cards(state, laid_off, laid_onto)
        steps += 1
    if not state.over:
        raise AssertionError(f"hand did not terminate within {max_steps} steps")
    return {
        "finish_type": state.finish_type,
        "finisher": state.finisher,
        "steps": steps,
        "scores": [p.score for p in state.players],
    }


def main(num_hands: int = 600) -> int:
    finishes: Counter = Counter()
    total_steps = 0
    for i in range(num_hands):
        n = 2 + (i % 3)            # cycle 2,3,4 players
        result = play_one_hand(n, seed=1234 + i)
        key = result["finish_type"] if result["finisher"] is not None else "exhausted"
        finishes[key] += 1
        total_steps += result["steps"]
    print(f"Played {num_hands} random hands, all invariants held "
          f"(106-card conservation + per-seat 14-card rule).")
    print(f"Average steps/hand: {total_steps / num_hands:.1f}")
    print("Finish types:")
    for k, v in finishes.most_common():
        print(f"  {k:14s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
