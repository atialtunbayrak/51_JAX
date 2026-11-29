"""Hand-written opponents: uniform random and five heuristic bots.

Each bot ranks the legal actions and plays the best one (`pick`); laydowns are read from the
PLAY slot features.

  greedy-normal         opens as soon as it can, lays off, sheds high cards
  elden-normal          lays down only when it can go out in the same turn (elden)
  greedy-double         goes double with >= 4 pairs and lays down as much as it can
  elden-double          goes double and holds its pairs until it can go out (or has 6)
  opportunistic-double  plays normal, but goes double or objects when it holds pairs
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import tables, candidates as cand
from ..action import (
    NUM_ACTIONS, A_DRAW, A_TAKE_DISCARD, A_ALLOW, A_BLOCK, A_COUNTER, A_DECLINE,
    A_DECLARE_DOUBLE, A_DECLARE_TUR, A_REVEAL_GOSTERGE, PLAY_BASE, LAYOFF_BASE, DISCARD_BASE,
    N_SLOTS,
)

K = tables.K
JOKER = tables.JOKER
PENALTY = jnp.asarray(tables.PENALTY_NP)
_max_pairs = cand.max_pairs
DECLARE_PAIRS = 4              # min formable pairs to commit to a double


def pick(prio: jax.Array, mask: jax.Array) -> jax.Array:
    """argmax of `prio` over the LEGAL actions only (illegal -> -inf)."""
    return jnp.argmax(jnp.where(mask, prio, -jnp.inf)).astype(jnp.int32)


def random_action(key: jax.Array, mask: jax.Array) -> jax.Array:
    return jax.random.categorical(key, jnp.where(mask, 0.0, -1e9)).astype(jnp.int32)


def _static_greedy() -> jax.Array:
    p = jnp.ones((NUM_ACTIONS,))
    p = p.at[A_DRAW].set(10.0).at[A_TAKE_DISCARD].set(5.0)
    p = p.at[A_ALLOW].set(20.0).at[A_DECLINE].set(20.0).at[A_BLOCK].set(5.0).at[A_COUNTER].set(5.0)
    p = p.at[PLAY_BASE:LAYOFF_BASE].set(50.0).at[LAYOFF_BASE:DISCARD_BASE].set(30.0)
    return p.at[DISCARD_BASE:].set(15.0 + PENALTY * 0.1)


_GREEDY_PRIO = _static_greedy()


def greedy_action(mask: jax.Array) -> jax.Array:
    """Static priority over the legal set (no state)."""
    return pick(_GREEDY_PRIO, mask)


# --------------------------------------------------------------------------- #
# shared pieces
# --------------------------------------------------------------------------- #
def _slot(state, i):
    """PLAY-slot features of the seat on the clock: [S] arrays."""
    return state.cand_feat[:, K + i]


def _goes_out(state):
    return _slot(state, 4) > 0.5


def _play_prio(state, base, w_pts=1.0, w_laid=0.0, w_isler=0.0, w_elden=0.0):
    """Priorities for the S PLAY slots: going out first, then the weighted score. `w_elden`: extra
    for a go-out that lays off nothing onto the table (only that one is an elden if it opens)."""
    real = _goes_out(state) & ~state.cand_layoff
    score = (base + 50.0 * _goes_out(state) + w_elden * real + w_pts * _slot(state, 0)
             + w_laid * _slot(state, 1) + w_isler * _slot(state, 8))
    return jnp.where(state.cand_valid, score, -1e9)


def _live_mask(hand: jax.Array) -> jax.Array:
    """[K] bool: a present card is in a meld/partial (>=2 of its rank, or a same-suit neighbour
    within 2 ranks); the rest is deadwood. The joker is always live."""
    h = hand[:52].reshape(4, 13)
    present = h > 0
    set_conn = h.sum(0) >= 2
    nb = jnp.zeros_like(present)
    for d in (1, 2):
        nb = nb | jnp.pad(present, ((0, 0), (d, 0)))[:, :13]
        nb = nb | jnp.pad(present, ((0, 0), (0, d)))[:, d:]
    live = (present & (set_conn[None, :] | nb)).reshape(52)
    return jnp.concatenate([live, jnp.array([True])])


def _deadwood_discards(hand):
    dead = (hand > 0) & ~_live_mask(hand)
    dw = jnp.where(dead, 2000.0 + PENALTY, PENALTY).at[JOKER].set(-1e6)
    return 5.0 + dw * 0.001


def _pair_discards(hand):
    _, consumed = _max_pairs(hand)
    dead = (hand > 0) & (consumed == 0)
    dw = jnp.where(dead, 2000.0 + PENALTY, jnp.where(consumed > 0, -1000.0, PENALTY)).at[JOKER].set(-1e6)
    return 5.0 + dw * 0.001


def _top(state):
    has = state.discard_len > 0
    top = state.discard[jnp.maximum(state.discard_len - 1, 0)]
    return has, jnp.clip(top, 0, K - 1)


def _must_place(state):
    return state.took_discard & (~state.placed_this_turn)


def _base(play, layoff=70.0):
    """Priority vector with the PLAY region set from `play` [S]."""
    p = jnp.full((NUM_ACTIONS,), 1.0)
    p = p.at[A_DRAW].set(50.0)
    p = p.at[A_ALLOW].set(65.0).at[A_DECLINE].set(65.0)
    p = p.at[A_DECLARE_TUR].set(-1e9)
    p = p.at[PLAY_BASE:LAYOFF_BASE].set(play)
    return p.at[LAYOFF_BASE:DISCARD_BASE].set(layoff + PENALTY * 0.01)


# --------------------------------------------------------------------------- #
# normal-route heuristics
# --------------------------------------------------------------------------- #
def _normal_common(state, play, take):
    seat = state.current_player
    hand = state.hands[seat]
    p = _base(play)
    for a in (A_DECLARE_DOUBLE, A_BLOCK, A_COUNTER):
        p = p.at[a].set(-1e9)
    # a closed take must be used: lay it (PLAY), else declaring double is the rule's escape
    forced = _must_place(state) & ~state.opened[seat]
    p = p.at[A_DECLARE_DOUBLE].set(jnp.where(forced, 0.5, p[A_DECLARE_DOUBLE]))
    p = p.at[A_TAKE_DISCARD].set(jnp.where(take, 60.0, 0.0))
    return p.at[DISCARD_BASE:].set(_deadwood_discards(hand))


def _take_useful_normal(state):
    """Opened: the mask already requires a lay-off. Closed: only if it opens with the card."""
    seat = state.current_player
    has, _ = _top(state)
    return has & (state.opened[seat] | (state.look[2] > 0.5))


def greedy_normal_action(state, mask):
    return pick(_normal_common(state, _play_prio(state, 100.0), _take_useful_normal(state)), mask)


def elden_normal_action(state, mask):
    """Hold the hand until a laydown goes out this turn (elden); once opened / forced, play on."""
    seat = state.current_player
    hand = state.hands[seat]
    can_go = (state.cand_valid & _goes_out(state)).any()
    ready = can_go | state.opened[seat] | _must_place(state)
    # a go-out is always taken (a x1 finish still beats being caught), the real elden first
    play = jnp.where(ready, _play_prio(state, 100.0, w_elden=40.0), -1e9)
    has, top = _top(state)
    ready_after = ((hand.at[top].add(1) > 0) & ~_live_mask(hand.at[top].add(1))).at[JOKER].set(False).sum() == 0
    take = _take_useful_normal(state) & (state.opened[seat] | ready_after)
    return pick(_normal_common(state, play, take), mask)


# --------------------------------------------------------------------------- #
# double-route heuristics
# --------------------------------------------------------------------------- #
def _makes_pair(state, hand):
    has, top = _top(state)
    return has & ((top == JOKER) | (hand[top] >= 1))


def _double_common(state, play):
    seat = state.current_player
    hand = state.hands[seat]
    n_pairs, _ = _max_pairs(hand)
    is_dbl = state.is_double[seat]
    p = _base(play, layoff=45.0)
    p = p.at[A_ALLOW].set(40.0).at[A_DECLINE].set(40.0)
    p = p.at[A_REVEAL_GOSTERGE].set(jnp.where(n_pairs >= 1, 112.0, 1.0))   # show it when pairing
    p = p.at[A_DECLARE_DOUBLE].set(jnp.where(n_pairs >= DECLARE_PAIRS, 100.0, -1e9))
    p = p.at[A_BLOCK].set(jnp.where(n_pairs >= 2, 85.0, -1e9))
    # objected to: counter counting the contested card itself (it's usually the pair we asked for)
    has, top = _top(state)
    n_with_top, _ = _max_pairs(hand.at[top].add(has.astype(jnp.int32)))
    p = p.at[A_COUNTER].set(jnp.where(n_with_top >= 2, 85.0, -1e9))
    mp = _makes_pair(state, hand)
    p = p.at[A_TAKE_DISCARD].set(jnp.where(is_dbl & mp, 108.0, jnp.where(mp, 60.0, 0.0)))
    # a closed non-double take resolves the must-use obligation the double way
    forced = _must_place(state) & ~state.opened[seat] & ~is_dbl
    p = p.at[A_DECLARE_DOUBLE].set(jnp.where(forced, 100.0, p[A_DECLARE_DOUBLE]))
    return p.at[DISCARD_BASE:].set(_pair_discards(hand))


def greedy_double_action(state, mask):
    return pick(_double_common(state, _play_prio(state, 95.0, w_pts=0.0, w_laid=10.0)), mask)


def elden_double_action(state, mask):
    seat = state.current_player
    n_pairs, _ = _max_pairs(state.hands[seat])
    can_go = (state.cand_valid & _goes_out(state)).any()
    ready = can_go | (n_pairs >= 6) | state.opened[seat] | _must_place(state)
    play = jnp.where(ready, _play_prio(state, 95.0, w_pts=0.0, w_laid=10.0, w_elden=40.0), -1e9)
    return pick(_double_common(state, play), mask)


def opportunistic_double_action(state, mask):
    """Normal by default; declares double on > 2 pairs, objects with a pair; only counters if
    it was going double anyway (> 2 pairs without the contested card)."""
    seat = state.current_player
    hand = state.hands[seat]
    is_dbl = state.is_double[seat]
    n_pairs, _ = _max_pairs(hand)
    play = _play_prio(state, 95.0, w_pts=jnp.where(is_dbl, 0.0, 1.0), w_laid=jnp.where(is_dbl, 10.0, 0.0))
    p = _normal_common(state, play, jnp.where(is_dbl, _makes_pair(state, hand), _take_useful_normal(state)))
    p = p.at[A_REVEAL_GOSTERGE].set(jnp.where(n_pairs >= 1, 112.0, 1.0))
    p = p.at[A_DECLARE_DOUBLE].set(jnp.where(n_pairs > 2, 105.0, p[A_DECLARE_DOUBLE]))
    p = p.at[A_BLOCK].set(jnp.where(n_pairs >= 1, 105.0, -1e9))
    p = p.at[A_COUNTER].set(jnp.where(n_pairs > 2, 85.0, -1e9))
    p = p.at[A_TAKE_DISCARD].set(jnp.where(is_dbl & _makes_pair(state, hand), 108.0, p[A_TAKE_DISCARD]))
    p = p.at[DISCARD_BASE:].set(jnp.where(is_dbl, _pair_discards(hand), _deadwood_discards(hand)))
    return pick(p, mask)


HEURISTICS = {
    "greedy-normal": greedy_normal_action,
    "greedy-double": greedy_double_action,
    "elden-normal": elden_normal_action,
    "elden-double": elden_double_action,
    "opportunistic-double": opportunistic_double_action,
}
