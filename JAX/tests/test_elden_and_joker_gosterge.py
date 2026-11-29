"""Elden and joker-gösterge rules.

  * Opening, laying off onto the table and finishing in the same turn is a normal finish (x1);
    an elden (x2, or x4 with the joker last) puts the whole hand down as the player's own melds.
  * A joker gösterge goes face up to the dealer in place of their 14th card; that hand has no
    gösterge.

    python JAX/tests/test_elden_and_joker_gosterge.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from test_jax_rules import ENV, S0, F, JOKER, _vec, _state, _find_meld, _valid_slots   # noqa: E402
from ellibir_jax.action import A_REVEAL_GOSTERGE, PLAY_BASE, DISCARD_BASE                # noqa: E402
from ellibir_jax.env import DECK_BASE                                                    # noqa: E402
import ellibir_jax.observation as obs_mod                                               # noqa: E402

S10_SK = [(9, 1), (10, 1), (11, 1), (12, 1)]        # 40 points
H10_HK = [(22, 1), (23, 1), (24, 1), (25, 1)]       # 40 points
D8, C2 = 33, 40


def _closed_p0_vs_table(hand):
    """P0 closed and on turn; P1 has opened with D5-D7 (a meld P0 could lay D8 off onto)."""
    ids = S0.meld_ids.at[:].set(-1).at[1, 0].set(_find_meld([30, 31, 32]))
    return _state(hand, meld_ids=ids, meld_count=jnp.array([0, 1, 0]), pair_cards=S0.pair_cards * 0,
                  opened=jnp.array([False, True, False]), is_double=jnp.array([False, False, False]))


def _go_out(s, left):
    v = _valid_slots(s)
    assert v and F(s, 4)[0] > 0.5, "slot 0 = the exact go-out"
    s2 = ENV.step(s, jnp.int32(PLAY_BASE))
    assert int(s2.hands[0].sum()) == 1 and int(s2.hands[0, left]) == 1, np.nonzero(np.asarray(s2.hands[0]))
    return s2, ENV.step(s2, jnp.int32(DISCARD_BASE + left))


def test_layoff_goout_is_normal():
    # the only go-out lays D8 off onto P1's D5-D7: a normal finish, the closed P2 pays 100 (not 200)
    s = _closed_p0_vs_table(_vec(*S10_SK, *H10_HK, (D8, 1), (C2, 1)))
    assert bool(s.cand_layoff[0]), "this go-out lays off"
    s2, s3 = _go_out(s, C2)
    assert bool(s2.laid_off_this_turn), "the go-out's lay-offs count as laying off this turn"
    assert bool(s3.terminated) and int(s3.finish_type) == 0 and int(s3.score[2]) == 100, \
        (int(s3.finish_type), list(map(int, s3.score)))
    # the same hand without D8 goes out with its own melds only: elden, P2 pays 200
    s = _closed_p0_vs_table(_vec(*S10_SK, *H10_HK, (C2, 1)))
    assert not bool(s.cand_layoff[0])
    _, s3 = _go_out(s, C2)
    assert int(s3.finish_type) == 1 and int(s3.score[2]) == 200
    print("  ok: open + lay off + finish = normal (P2 100); own melds only = elden (P2 200)")


def test_search_prefers_real_elden():
    # S10-SK, H10-HK, D8 + a joker, D5-D7 on the table. Two go-outs:
    #   (a) lay D8 off, discard the joker  -- was scored elden + joker x4, is now normal x1;
    #   (b) the joker into a meld, discard D8 -- elden x2.
    # The search must offer (b) and it must score x2.
    s = _closed_p0_vs_table(_vec(*S10_SK, *H10_HK, (D8, 1), (JOKER, 1)))
    assert not bool(s.cand_layoff[0]), "slot 0 must be the go-out without lay-offs"
    assert F(s, 5)[0] < 0.5, "it does not keep the joker for last"
    _, s3 = _go_out(s, D8)
    assert int(s3.finish_type) == 1 and int(s3.score[2]) == 200, (int(s3.finish_type), list(map(int, s3.score)))
    print("  ok: the go-out search prefers the real elden (x2) over the lay-off + joker-last finish (x1)")


def _joker_deck(seed):
    deck = jax.random.permutation(jax.random.PRNGKey(seed), DECK_BASE)
    j = int(jnp.argmax(deck == JOKER))
    return deck.at[j].set(deck[0]).at[0].set(JOKER)


def test_joker_gosterge_deal():
    for dealer in range(3):
        deck = _joker_deck(10 + dealer)
        s = ENV.refresh(ENV._deal(jax.random.PRNGKey(5), dealer, deck=deck))
        starter = (dealer + 1) % 3
        sizes = list(map(int, s.hands.sum(1)))
        want = [14, 14, 14]
        want[starter] = 15
        assert sizes == want, (dealer, sizes)
        assert int(s.gosterge_joker) == dealer and not bool(s.gosterge_available)
        assert int(s.hands[dealer, JOKER]) >= 1 and int(s.known[dealer, JOKER]) >= 1, "the joker is public"
        assert int(s.stock_top) + 1 == ENV.stock_size, "the stock keeps its length"
        assert int(s.deck[0]) != JOKER or int((deck == JOKER).sum()) == 2
        total = int(s.hands.sum()) + int(s.stock_top) + 1
        assert total == 106, total
        # the new stock bottom is a hidden card: nobody counts it as seen
        bottom = int(s.deck[0])
        for seat in range(3):
            dead = np.asarray(obs_mod.dead_counts(s, seat))
            known_o = int(sum(int(s.known[p, bottom]) for p in range(3) if p != seat))
            assert dead[bottom] == min(known_o, 2), (seat, bottom, dead[bottom], known_o)
        # nobody can show or take a gösterge this hand
        for seat in range(3):
            st = ENV.refresh(s.replace(to_act=jnp.int32(seat), phase=jnp.int32(0)))
            assert not bool(st.legal_action_mask[A_REVEAL_GOSTERGE])
    # a normal deck is unchanged: gösterge = bottom card, public
    s = ENV.refresh(ENV._deal(jax.random.PRNGKey(5)))
    if int(s.deck[0]) != JOKER:
        assert int(s.gosterge) == int(s.deck[0]) and bool(s.gosterge_available) and int(s.gosterge_joker) == -1
    print("  ok: joker gösterge -> dealer (13 + joker), starter 15, stock length kept, bottom hidden, no reveal")


def main():
    for fn in (test_layoff_goout_is_normal, test_search_prefers_real_elden, test_joker_gosterge_deal):
        print(fn.__name__)
        fn()
    print("\nElden / joker-gosterge tests passed.")


if __name__ == "__main__":
    main()
