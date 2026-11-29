"""The environment State: a pytree dataclass of fixed-shape arrays.

The standard RL fields come first (`current_player`, `legal_action_mask`, `rewards`,
`terminated`, `truncated`, `step_count`), then the game state and the laydown candidates
(`cand_*`) that the PLAY slots refer to. `EllibirEnv.refresh` recomputes the candidates, the
mask and `current_player` after each transition. Build states with `EllibirEnv`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import tables
from ._src.struct import dataclass
from .action import NUM_ACTIONS, MAX_MELDS, MAX_PLAYERS, TABLE_MELD_SLOTS, N_SLOTS  # noqa: F401

K = tables.K                 # 53 card kinds
JOKER = tables.JOKER         # 52
M = tables.NUM_MELDS         # structural meld types

DECK_N = 106                 # cards in the doubled deck
P_DEFAULT = 3                # project default player count (sizes the no-arg defaults)
MAX_LAID = 4                 # melds in one laydown candidate
CAND_FEAT = K + 16           # per-candidate features: cards-kept plane + 16 scalars

# finish multipliers: normal / elden / elden+joker / tur
FINISH_MULT = jnp.array([1, 2, 4, 8], dtype=jnp.int32)
LOOK_N = 9                   # look-ahead features (state.look)


@dataclass
class State:
    # ---- standard RL interface ------------------------------------------ #
    current_player: jax.Array = jnp.int32(0)                       # whose decision (= actor())
    legal_action_mask: jax.Array = jnp.zeros(NUM_ACTIONS, jnp.bool_)
    rewards: jax.Array = jnp.zeros(P_DEFAULT, jnp.float32)         # per-step reward (terminal)
    terminated: jax.Array = jnp.bool_(False)
    truncated: jax.Array = jnp.bool_(False)
    step_count: jax.Array = jnp.int32(0)

    # ---- shared zones --------------------------------------------------- #
    key: jax.Array = jax.random.PRNGKey(0)
    deck: jax.Array = jnp.zeros(DECK_N, jnp.int32)               # shuffled kinds; deck[0] = stock bottom
    stock_top: jax.Array = jnp.int32(-1)                          # deck[stock_top] = next draw, -1 empty
    discard: jax.Array = jnp.full(DECK_N, -1, jnp.int32)
    discard_owner: jax.Array = jnp.full(DECK_N, -1, jnp.int32)    # seat that threw each pile card
    discard_len: jax.Array = jnp.int32(0)
    last_discarder: jax.Array = jnp.int32(-1)
    locked_discard_index: jax.Array = jnp.int32(-1)              # the tur joker can't be taken
    gosterge: jax.Array = jnp.int32(-1)                          # indicator kind dealt at deck[0]
    gosterge_available: jax.Array = jnp.bool_(True)             # still at the stock bottom, unswapped
    gosterge_revealed: jax.Array = jnp.zeros(P_DEFAULT, jnp.bool_)
    gosterge_joker: jax.Array = jnp.int32(-1)                    # the gosterge came up a joker and went to
                                                                 # this seat: no gosterge this hand, the
                                                                 # stock bottom is a hidden card

    # ---- per-player ----------------------------------------------------- #
    hands: jax.Array = jnp.zeros((P_DEFAULT, K), jnp.int32)       # multiset counts
    known: jax.Array = jnp.zeros((P_DEFAULT, K), jnp.int32)       # publicly-known hand cards
    opened: jax.Array = jnp.zeros(P_DEFAULT, jnp.bool_)
    is_double: jax.Array = jnp.zeros(P_DEFAULT, jnp.bool_)
    score: jax.Array = jnp.zeros(P_DEFAULT, jnp.int32)            # this hand's penalty (low wins)
    meld_ids: jax.Array = jnp.full((P_DEFAULT, MAX_MELDS), -1, jnp.int32)
    meld_count: jax.Array = jnp.zeros(P_DEFAULT, jnp.int32)
    pair_count: jax.Array = jnp.zeros(P_DEFAULT, jnp.int32)
    pair_cards: jax.Array = jnp.zeros((P_DEFAULT, K), jnp.int32)
    drew_stock_ever: jax.Array = jnp.zeros(P_DEFAULT, jnp.bool_)  # any stock draw this hand (gösterge proof)
    pickups_double: jax.Array = jnp.zeros(P_DEFAULT, jnp.int32)   # discards taken while double
    turns: jax.Array = jnp.zeros(P_DEFAULT, jnp.int32)            # turns completed this hand
    last_disc: jax.Array = jnp.full(P_DEFAULT, -1, jnp.int32)     # each seat's latest discard
    last_disc_fresh: jax.Array = jnp.zeros(P_DEFAULT, jnp.bool_)  # ... was the card it got that turn
    fed: jax.Array = jnp.zeros((P_DEFAULT, P_DEFAULT), jnp.int32)  # fed[a, b]: b used a's discard
    match_score: jax.Array = jnp.zeros(P_DEFAULT, jnp.int32)      # cumulative match penalty (0 = default)
    hands_left: jax.Array = jnp.int32(11)                         # hands left in the match incl. this one

    # ---- in-turn working state ------------------------------------------ #
    to_act: jax.Array = jnp.int32(0)
    phase: jax.Array = jnp.int32(1)                              # 0 = draw, 1 = table
    barrier: jax.Array = jnp.int32(51)                           # baraj
    double_declared: jax.Array = jnp.bool_(False)
    opened_this_turn: jax.Array = jnp.bool_(False)
    drew_stock_this_turn: jax.Array = jnp.bool_(False)
    received_card: jax.Array = jnp.int32(-1)                     # card drawn / taken this turn
    tur_declared: jax.Array = jnp.bool_(False)
    tur_player: jax.Array = jnp.int32(-1)
    tur_waits: jax.Array = jnp.zeros(K, jnp.bool_)               # cards that free the tur joker

    # ---- discard pickup + objection contest ---------------- #
    took_discard: jax.Array = jnp.bool_(False)
    taken_card: jax.Array = jnp.int32(-1)
    taken_from: jax.Array = jnp.int32(-1)                        # who threw the taken card
    placed_this_turn: jax.Array = jnp.bool_(False)               # the taken card has been used
    laid_off_this_turn: jax.Array = jnp.bool_(False)             # laid off onto the table this turn: a double
    dbl_reactive_this_turn: jax.Array = jnp.bool_(False)         # the seat on turn declared double this turn
                                                                 # while another seat was already double
                                                                 # (training: the dumb-double penalty)
                                                                 # lays off once a turn; and it is no elden
    gosterge_swapping: jax.Array = jnp.bool_(False)   # chose "swap the gösterge": the next card picked goes to the slot
    gosterge_swapped_by: jax.Array = jnp.int32(-1)    # the seat that swapped the gösterge (-1 = not swapped)
    gosterge_swap_turn: jax.Array = jnp.int32(-1)     # that seat's turn number when it swapped
    meld_fresh: jax.Array = jnp.zeros((P_DEFAULT, MAX_MELDS), jnp.bool_)  # laid this turn: no lay-offs onto it
    pair_fresh: jax.Array = jnp.zeros(K, jnp.bool_)   # kinds the seat on turn laid as pairs this turn
    contest_stage: jax.Array = jnp.int32(0)                      # 0 none | 1 discarder | 2 taker
    contest_taker: jax.Array = jnp.int32(-1)
    contest_discarder: jax.Array = jnp.int32(-1)

    # ---- per-decision laydown candidates (PLAY slots), set by refresh ---- #
    cand_valid: jax.Array = jnp.zeros(N_SLOTS, jnp.bool_)
    cand_melds: jax.Array = jnp.full((N_SLOTS, MAX_LAID), -1, jnp.int32)
    cand_pairs: jax.Array = jnp.zeros((N_SLOTS, K), jnp.int32)    # cards laid as pairs
    cand_swap: jax.Array = jnp.zeros(N_SLOTS, jnp.bool_)          # folds in the gösterge swap
    cand_give: jax.Array = jnp.full(N_SLOTS, -1, jnp.int32)       # card given up by the swap
    cand_layoff: jax.Array = jnp.zeros(N_SLOTS, jnp.bool_)        # go-out: also lay off the rest
    go_lay: jax.Array = jnp.zeros(K, jnp.int32)                   # exact go-out: cards laid off
    go_table: jax.Array = jnp.full((P_DEFAULT * MAX_MELDS,), -1, jnp.int32)  # table melds after
    go_left: jax.Array = jnp.int32(-1)                            # exact go-out: the card left to discard
    go_pair_cards: jax.Array = jnp.zeros((P_DEFAULT, K), jnp.int32)  # table pairs after its joker swaps
    cand_feat: jax.Array = jnp.zeros((N_SLOTS, CAND_FEAT), jnp.float32)
    tur_ok: jax.Array = jnp.bool_(False)                          # DECLARE_TUR legal (complete hand)
    tur_wait_cand: jax.Array = jnp.zeros(K, jnp.bool_)            # waits if tur is declared now
    look: jax.Array = jnp.zeros(LOOK_N, jnp.float32)              # look-ahead features (to_act)

    # ---- termination ---------------------------------------------------- #
    finisher: jax.Array = jnp.int32(-1)
    finish_type: jax.Array = jnp.int32(0)                        # 0 normal, 1 elden, 2 elden+joker, 3 tur
    dealer: jax.Array = jnp.int32(0)
