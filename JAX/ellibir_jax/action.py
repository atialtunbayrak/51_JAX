"""Flat, maskable action space (131 actions); `legal_action_mask` gates it.

    0          DRAW_STOCK
    1          TAKE_DISCARD       request the top discard (may start the objection contest)
    2          DECLARE_DOUBLE     commit to the pairs route (baraj -> 101)
    3          DECLARE_TUR        complete hand + spare joker: discard the joker (x8 setup)
    4          REVEAL_GOSTERGE    show your copy of the gösterge (before your first stock draw)
    5..8       ALLOW / OBJECT / COUNTER / GIVE_UP   the objection contest
    9..24      PLAY slot i        lay down candidate i, a complete laydown listed by the env
    25..77     LAYOFF c           lay card c onto a table meld (target picked automatically)
    78..130    DISCARD c          discard card kind c (ends the turn; may finish the hand)

A PLAY slot's meaning changes per state: the env stores up to 16 candidates with their
features, and the network scores each candidate from its features.
"""

from __future__ import annotations

from . import tables

K = tables.K                 # 53 card kinds

# ---- fixed capacities (shared with state.py) ---------------------------- #
MAX_PLAYERS = 4              # state arrays sized for the max so NUM_ACTIONS is static
MAX_MELDS = 6                # melds a single player can own (<= 14 cards laid -> <= 4 melds)
TABLE_MELD_SLOTS = MAX_PLAYERS * MAX_MELDS
N_SLOTS = 16                 # PLAY candidates offered per decision

# ---- region offsets ----------------------------------------------------- #
A_DRAW = 0
A_TAKE_DISCARD = 1
A_DECLARE_DOUBLE = 2
A_DECLARE_TUR = 3
A_REVEAL_GOSTERGE = 4
A_ALLOW = 5                  # contest: discarder allows the pickup
A_BLOCK = 6                  # contest: discarder objects by declaring double
A_COUNTER = 7                # contest: closed taker counters (declares double) and takes anyway
A_DECLINE = 8                # contest: taker gives the card up and draws from stock
PLAY_BASE = 9                # PLAY_BASE + i -> lay down candidate i
LAYOFF_BASE = PLAY_BASE + N_SLOTS
DISCARD_BASE = LAYOFF_BASE + K
NUM_ACTIONS = DISCARD_BASE + K
NUM_FIXED = NUM_ACTIONS - N_SLOTS    # actions with a fixed meaning (scored by the plain head)


def is_play(action):
    return (action >= PLAY_BASE) & (action < LAYOFF_BASE)


def is_layoff(action):
    return (action >= LAYOFF_BASE) & (action < DISCARD_BASE)


def is_discard(action):
    return action >= DISCARD_BASE


def play_slot(action):
    return action - PLAY_BASE


def layoff_card(action):
    return action - LAYOFF_BASE


def discard_kind(action):
    return action - DISCARD_BASE
