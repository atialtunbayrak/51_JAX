"""Exploration-floor helpers (used by the 4-player recipe).

  * `stopping.take_decision`: a useful discard pickup (a closed normal seat that can open with
    the top discard, or a double that it gives a pair).
  * `stopping.pairs_held`: the formable pairs that the first-double floor is gated on.
  * The take floor's hinge has a gradient below the floor and none above it.

    python JAX/tests/test_exploration_floors.py
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from test_jax_rules import ENV, S0, JOKER, _vec                          # noqa: E402
from ellibir_jax.action import A_DRAW, A_TAKE_DISCARD, A_DECLARE_DOUBLE, NUM_ACTIONS   # noqa: E402
from ellibir_jax.train import stopping                                   # noqa: E402
from ellibir_jax.train.ppo import _floor                                 # noqa: E402

# S10 SJ SQ SK (40 points) + H10 HJ: 51 needs the HQ. Loose: S2 S6 H3 D4 D8 C5 C7 C9
RUN40 = [(9, 1), (10, 1), (11, 1), (12, 1)]
HALF = [(22, 1), (23, 1)]
LOOSE = [(1, 1), (5, 1), (15, 1), (29, 1), (33, 1), (43, 1), (45, 1), (47, 1)]
HQ, C2, D8 = 24, 40, 33


def _draw_state(hand, top, is_double=(False, False, False), opened=(False, False, False)):
    """P0 to act before drawing; P2 (the seat before it) just threw `top`."""
    disc = S0.discard.at[:].set(-1).at[0].set(top)
    owner = S0.discard_owner.at[0].set(2)
    s = S0.replace(hands=S0.hands.at[0].set(hand), to_act=jnp.int32(0), phase=jnp.int32(0),
                   discard=disc, discard_owner=owner, discard_len=jnp.int32(1),
                   last_discarder=jnp.int32(2), is_double=jnp.array(is_double),
                   opened=jnp.array(opened), contest_stage=jnp.int32(0),
                   locked_discard_index=jnp.int32(-1),
                   gosterge_available=jnp.bool_(False))        # no goesterge pair in the counts
    return ENV.refresh(s)


def test_take_decision_closed_seat():
    hand = _vec(*RUN40, *HALF, *LOOSE)
    assert int(hand.sum()) == 14
    s = _draw_state(hand, HQ)
    assert bool(s.legal_action_mask[A_TAKE_DISCARD]) and float(s.look[2]) > 0.5, "HQ opens the hand"
    assert bool(stopping.take_decision(s, jnp.int32(0))), "a closed seat that can open with the card: K"
    assert not bool(stopping.take_decision(s, jnp.int32(1))), "only the seat on turn"
    s = _draw_state(hand, C2)
    assert bool(s.legal_action_mask[A_TAKE_DISCARD]) and float(s.look[2]) < 0.5
    assert not bool(stopping.take_decision(s, jnp.int32(0))), "a take that cannot open forces a double: not K"
    s = _draw_state(hand, HQ).replace(phase=jnp.int32(1))
    assert not bool(stopping.take_decision(ENV.refresh(s), jnp.int32(0))), "after drawing: not K"
    print("  ok: closed seat -- K only when the top discard opens the hand, before drawing")


def test_take_decision_double_and_opened():
    hand = _vec(*RUN40, *HALF, *LOOSE)
    s = _draw_state(hand, D8, is_double=(True, False, False))
    assert bool(stopping.take_decision(s, jnp.int32(0))), "a double holding the D8 pairs the D8: K"
    s = _draw_state(hand, C2, is_double=(True, False, False))
    assert bool(s.legal_action_mask[A_TAKE_DISCARD]), "a double may take any card"
    assert not bool(stopping.take_decision(s, jnp.int32(0))), "no twin in hand: not K"
    s = _draw_state(hand, HQ, opened=(True, False, False))
    assert not bool(stopping.take_decision(s, jnp.int32(0))), "an opened normal seat: not K"
    print("  ok: a double -- K when the card makes a pair; an opened seat -- never")


def test_pairs_held_counts_formable_pairs():
    # four natural pairs + six singles; then the same with a joker (pairs a single: five)
    four = _vec((1, 2), (5, 2), (15, 2), (29, 2), (33, 1), (43, 1), (45, 1), (47, 1), (9, 1), (22, 1))
    s = _draw_state(four, C2)
    assert int(stopping.pairs_held(s)) == 4, int(stopping.pairs_held(s))
    s = _draw_state(four.at[22].add(-1).at[JOKER].add(1), C2)
    assert int(stopping.pairs_held(s)) == 5, int(stopping.pairs_held(s))
    s = _draw_state(_vec(*RUN40, *HALF, *LOOSE), C2)
    assert int(stopping.pairs_held(s)) == 0
    print("  ok: pairs_held = natural pairs + jokers pairing singles")


def test_take_floor_gradient():
    """P(take) collapsed (logit 20 under drawing): the hinge still pulls the take logit up;
    above the floor it is exactly zero (the policy gradient alone decides)."""
    mask = jnp.zeros((1, NUM_ACTIONS), bool).at[0, A_DRAW].set(True).at[0, A_TAKE_DISCARD].set(True) \
        .at[0, A_DECLARE_DOUBLE].set(True)
    hold = jnp.zeros((1, NUM_ACTIONS), bool).at[0, A_TAKE_DISCARD].set(True)

    def hinge_of(gap):
        logits = jnp.zeros((1, NUM_ACTIONS)).at[0, A_TAKE_DISCARD].set(gap).at[0, A_DECLARE_DOUBLE].set(-4.0)
        return _floor(logits, mask, hold, 0.2)[0][0]

    g = float(jax.grad(hinge_of)(-20.0))
    assert g < -0.99, f"collapsed: d hinge / d take-logit ~ -1, got {g}"
    h, p = _floor(jnp.zeros((1, NUM_ACTIONS)).at[0, A_DECLARE_DOUBLE].set(-4.0), mask, hold, 0.2)
    assert float(h[0]) == 0.0 and abs(float(p[0]) - 1 / (2 + np.exp(-4.0))) < 1e-4, (h, p)
    assert float(jax.grad(hinge_of)(0.0)) == 0.0, "above the floor: no gradient"
    print(f"  ok: hinge gradient {g:+.3f} at a collapsed take, 0 above the floor")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("\np4 tests passed.")
