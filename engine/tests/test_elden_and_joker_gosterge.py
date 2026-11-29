"""Elden and joker-gösterge rules in the plain-Python engine: opening, laying off and
finishing in one turn is a normal finish, and a joker gösterge goes to the dealer.

Run:  python -m engine.tests.test_elden_and_joker_gosterge
"""
from __future__ import annotations

from ..action import Discard, LayOff
from ..cards import Card
from ..game import GameEngine as E
from ..meld import enumerate_melds
from .test_rules import C, JK, S, H, D, Cl, run, mkstate, set_player, open_with_for, check
from collections import Counter


def test_open_layoff_finish_is_normal():
    print("test_open_layoff_finish_is_normal")
    # P0 opens S10-SK + H10-HK (80), lays D8 off onto P1's D5-D7, discards C2: normal, not elden
    st = mkstate([run(S, 10, 13) + run(H, 10, 13) + [C(D, 8), C(Cl, 2)], [C(Cl, 4)], [C(Cl, 5)]],
                 to_act=0, phase="table")
    set_player(st, 1, opened=True, melds=enumerate_melds(Counter(run(D, 5, 7)))[:1])
    E.apply(st, open_with_for(st, run(S, 10, 13), run(H, 10, 13)))
    E.apply(st, LayOff(card=C(D, 8), target_player=1, target_meld=0))
    check("laid off this turn", st.laid_off_this_turn)
    E.apply(st, Discard(card=C(Cl, 2)))
    check("finish type normal", st.finish_type == "normal")
    check("closed P2 pays 100 (not 200)", st.players[2].score == 100)
    # the same, discarding a joker as the last card: still normal (was elden + joker x4)
    st = mkstate([run(S, 10, 13) + run(H, 10, 13) + [C(D, 8), JK], [C(Cl, 4)], [C(Cl, 5)]],
                 to_act=0, phase="table")
    set_player(st, 1, opened=True, melds=enumerate_melds(Counter(run(D, 5, 7)))[:1])
    E.apply(st, open_with_for(st, run(S, 10, 13), run(H, 10, 13)))
    E.apply(st, LayOff(card=C(D, 8), target_player=1, target_meld=0))
    E.apply(st, Discard(card=JK))
    check("joker last after a lay-off: normal", st.finish_type == "normal")
    check("closed P2 pays 100 (not 400)", st.players[2].score == 100)


def test_joker_gosterge_deal():
    print("test_joker_gosterge_deal")
    found = 0
    for seed in range(4000):
        for n in (2, 3, 4):
            st = E.new_hand(n, dealer=seed % n, seed=seed)
            dealer, starter = seed % n, (seed % n + 1) % n
            sizes = [len(p.hand) for p in st.players]
            want = [14] * n
            want[starter] = 15
            assert sizes == want, (seed, n, sizes)
            assert st.total_cards() == 106
            if st.gosterge_joker is not None:
                found += 1
                assert st.gosterge_joker == dealer and st.gosterge is None and not st.gosterge_available
                assert any(c.joker for c in st.players[dealer].hand)
                assert st.players[dealer].known[JK] >= 1
                assert len(st.stock) == 106 - 14 * n - 1
                for seat in range(n):
                    st.to_act = seat
                    assert not E._reveal_gosterge_actions(st, seat)
            else:
                assert st.gosterge is not None and not st.gosterge.joker
        if found >= 20:
            break
    check(f"joker gösterge deals seen and correct ({found})", found >= 20)


def main():
    test_open_layoff_finish_is_normal()
    test_joker_gosterge_deal()
    print("\nElden / joker-gosterge tests passed.")


if __name__ == "__main__":
    main()
