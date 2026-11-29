"""The reactive-double penalty and the elden bots.

  * Going double after another seat did, in a turn that ends without taking the discard,
    opening or going out, is charged by the reward's `dumb_double` term.
  * The elden bots go out with their own melds (x2), not with lay-offs (x1).

    python JAX/tests/test_double_penalty_and_bots.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from test_jax_rules import ENV, S0, F, JOKER, _vec, _state, _find_meld, _valid_slots   # noqa: E402
from ellibir_jax.action import A_DECLARE_DOUBLE, A_DRAW, PLAY_BASE, LAYOFF_BASE, DISCARD_BASE  # noqa: E402
from ellibir_jax.train.rewards import make_reward_fn                                    # noqa: E402
from ellibir_jax.train import baselines as bl                                           # noqa: E402

PARTS = make_reward_fn({"dumb_double_pen": 0.4}).parts
B1 = lambda s: jax.tree_util.tree_map(lambda x: x[None], s)
# a hand of loose cards: no pairs, no melds (S2, S6, H3, H9, D4, D10, C5, C8, CJ, S13, H12, D1, C13, D7)
LOOSE = [(1, 1), (5, 1), (15, 1), (21, 1), (29, 1), (35, 1), (43, 1), (46, 1), (49, 1), (12, 1),
         (24, 1), (26, 1), (51, 1), (32, 1)]


def _dumb_term(s, a):
    st = ENV.step(s, jnp.int32(a))
    _, sb = PARTS(B1(s), B1(st), jnp.array([a], jnp.int32), s.legal_action_mask[None],
                  jnp.array([s.current_player]), jnp.float32(0.0))   # shaping off: the term is objective
    return float(sb.get("dumb_double", jnp.zeros(1))[0]), st


def _draw_phase(is_double):
    return _state(_vec(*LOOSE), phase=jnp.int32(0), is_double=jnp.array(is_double),
                  opened=jnp.array([False, False, False]))


def test_dumb_double_after_another_double():
    s = _draw_phase([False, True, False])
    assert bool(s.legal_action_mask[A_DECLARE_DOUBLE]), "declaring double is legal before drawing"
    t, s = _dumb_term(s, A_DECLARE_DOUBLE)
    assert t == 0.0 and bool(s.dbl_reactive_this_turn), "flagged when declared, charged at the turn's end"
    t, s = _dumb_term(s, A_DRAW)
    assert t == 0.0
    a = DISCARD_BASE + int(np.nonzero(np.asarray(s.legal_action_mask[DISCARD_BASE:]))[0][0])
    t, s2 = _dumb_term(s, a)
    assert abs(t + 0.4) < 1e-6, f"the turn ends with nothing done: -0.4, got {t}"
    assert not bool(s2.dbl_reactive_this_turn), "cleared with the turn"
    print("  ok: double after another double, then draw + discard -> -0.4 at the discard")


def test_first_double_is_not_dumb():
    s = _draw_phase([False, False, False])
    t, s = _dumb_term(s, A_DECLARE_DOUBLE)
    assert not bool(s.dbl_reactive_this_turn)
    _, s = _dumb_term(s, A_DRAW)
    a = DISCARD_BASE + int(np.nonzero(np.asarray(s.legal_action_mask[DISCARD_BASE:]))[0][0])
    t, _ = _dumb_term(s, a)
    assert t == 0.0, "going double first is not the dumb double"
    print("  ok: the first double at the table is not charged")


def test_elden_bot_prefers_real_elden():
    # S10-SK, H10-HK, D8 + a joker, D5-D7 on P1's table: going out by laying D8 off (x1 now) or
    # with the joker in a meld of its own (a real elden, x2)
    hand = _vec((9, 1), (10, 1), (11, 1), (12, 1), (22, 1), (23, 1), (24, 1), (25, 1), (33, 1), (JOKER, 1))
    ids = S0.meld_ids.at[:].set(-1).at[1, 0].set(_find_meld([30, 31, 32]))
    s = _state(hand, meld_ids=ids, meld_count=jnp.array([0, 1, 0]), pair_cards=S0.pair_cards * 0,
               opened=jnp.array([False, True, False]), is_double=jnp.array([False, False, False]))
    v = _valid_slots(s)
    goes = [i for i in v if F(s, 4)[i] > 0.5]
    assert goes, "there is a go-out"
    for name in ("elden-normal", "elden-double"):
        a = int(bl.HEURISTICS[name](s, s.legal_action_mask))
        assert PLAY_BASE <= a < LAYOFF_BASE, f"{name} goes out ({a})"
        slot = a - PLAY_BASE
        assert F(s, 4)[slot] > 0.5 and not bool(s.cand_layoff[slot]), \
            f"{name} picks the real elden (slot {slot}, lays off {bool(s.cand_layoff[slot])})"
    print(f"  ok: the elden bots go out with their own melds (go-outs offered: {goes})")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("\nv7 tests passed.")
