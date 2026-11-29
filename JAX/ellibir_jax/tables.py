"""Static meld tables, built once from the plain-Python game code and cached.

Every meld type is listed once. Types are structural: a run is (suit, window, which cells are
jokers) and a set is (rank, suits, number of jokers), so ♠5 ♠6 + JK as 4-5-6 and as 5-6-7 are
different types with different points and lay-off ends.

Main arrays (M meld types, K = 53 card kinds): MELD_CARDS [M, K], MELD_VALUE [M], MELD_SIZE [M],
MELD_KIND [M] (0 run, 1 set), LAYOFF [M, K] (meld after laying off card k, else -1),
JOKER_REPL [M, K], PENALTY [K], KIND_COUNT [K], plus run windows (WIN_*), joker patterns
(PAT_ID) and set ids (SET_IDS) for finding a hand's melds quickly.

Cached to `_tables_v3.npz` next to this file.
"""

from __future__ import annotations

import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

K = 53                 # card kinds (0..51 ranked, 52 = joker)
JOKER = 52
_CACHE = Path(__file__).with_name("_tables_v3.npz")


def _repo_root() -> Path:
    # JAX/ellibir_jax/tables.py -> repo root is two parents up
    return Path(__file__).resolve().parents[2]


def _sig(m):
    """Structural identity of a meld (runs keep the window + joker cells)."""
    if m.kind == "run":
        return ("r", m.suit, m.start, m.length, tuple(sorted(m.joker_values)))
    return ("s", m.rank, tuple(sorted(m.suits)), m.num_jokers)


def _build_with_engine():
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from engine.cards import Card                      # noqa: E402
    from engine.meld import Meld, layoff_onto, value_to_rank

    joker = Card.make_joker()
    melds, windows = [], []
    for suit in range(4):
        for start in range(1, 13):
            for length in range(3, 15):
                end = start + length - 1
                if end > 14:
                    break                               # (start 1, length 14 = the full A..A run)
                windows.append((suit, start, length))
                cells = list(range(start, end + 1))
                pats = [()] + [(a,) for a in cells] + [(a, b) for a, b in combinations(cells, 2)]
                for pat in pats:
                    if length - len(pat) < 1:           # a meld needs >= 1 natural
                        continue
                    nat = [Card.ranked(suit, value_to_rank(v)) for v in cells if v not in pat]
                    melds.append(Meld(kind="run", cards=nat + [joker] * len(pat), suit=suit,
                                      start=start, length=length, joker_values=tuple(pat)))
    set_start = len(melds)
    for rank in range(1, 14):
        for n_suits in range(1, 5):
            for suits in combinations(range(4), n_suits):
                for j in range(0, 3):
                    if 3 <= n_suits + j <= 4:
                        melds.append(Meld(kind="set", rank=rank, suits=tuple(suits), num_jokers=j,
                                          cards=[Card.ranked(s, rank) for s in suits] + [joker] * j))

    sig_to_id = {_sig(m): i for i, m in enumerate(melds)}
    assert len(sig_to_id) == len(melds), "structural meld signatures must be unique"
    M = len(melds)
    meld_cards = np.zeros((M, K), np.int8)
    meld_value = np.zeros((M,), np.int32)
    meld_size = np.zeros((M,), np.int8)
    meld_kind = np.zeros((M,), np.int8)
    joker_repl = np.zeros((M, K), np.int8)
    for i, m in enumerate(melds):
        for c in m.cards:
            meld_cards[i, c.index] += 1
        meld_value[i] = m.value()
        meld_size[i] = m.size
        meld_kind[i] = 0 if m.kind == "run" else 1
        if m.kind == "run":
            for v in m.joker_values:                    # the natural the joker stands for
                joker_repl[i, Card.ranked(m.suit, value_to_rank(v)).index] = 1
        elif m.num_jokers:
            for s in range(4):                          # any missing suit of the rank
                if s not in m.suits:
                    joker_repl[i, Card.ranked(s, m.rank).index] = 1

    layoff = np.full((M, K), -1, np.int32)
    for i, m in enumerate(melds):
        for ci in range(K):
            r = layoff_onto(m, Card.from_index(ci))
            if r is not None:
                layoff[i, ci] = sig_to_id.get(_sig(r), -1)

    W = len(windows)
    win_suit = np.array([w[0] for w in windows], np.int32)
    win_start = np.array([w[1] for w in windows], np.int32)
    win_len = np.array([w[2] for w in windows], np.int32)
    win_cells = np.zeros((W, 14), bool)
    pat_id = np.full((W, 15, 15), -1, np.int32)
    for w, (suit, start, length) in enumerate(windows):
        cells = list(range(start, start + length))
        win_cells[w, [v - 1 for v in cells]] = True
        pat_id[w, 0, 0] = sig_to_id[("r", suit, start, length, ())]
        for a in cells:
            pat_id[w, a, 0] = sig_to_id[("r", suit, start, length, (a,))]
        for a, b in combinations(cells, 2):
            if length - 2 >= 1:
                pat_id[w, a, b] = sig_to_id[("r", suit, start, length, (a, b))]
    set_ids = np.arange(set_start, M, dtype=np.int32)

    penalty = np.array([Card.from_index(i).penalty_value() for i in range(K)], np.int32)
    kind_count = np.full((K,), 2, np.int8)
    out = dict(MELD_CARDS=meld_cards, MELD_VALUE=meld_value, MELD_SIZE=meld_size,
               MELD_KIND=meld_kind, LAYOFF=layoff, JOKER_REPL=joker_repl, PENALTY=penalty,
               KIND_COUNT=kind_count, WIN_SUIT=win_suit, WIN_START=win_start, WIN_LEN=win_len,
               WIN_CELLS=win_cells, PAT_ID=pat_id, SET_IDS=set_ids)
    np.savez(_CACHE, **out)
    return out


def _load() -> dict:
    if _CACHE.exists():
        with np.load(_CACHE) as z:
            return {k: z[k] for k in z.files}
    return _build_with_engine()


_np = _load()

# numpy views (handy for host-side checks / table generation)
MELD_CARDS_NP = _np["MELD_CARDS"]
MELD_VALUE_NP = _np["MELD_VALUE"]
MELD_SIZE_NP = _np["MELD_SIZE"]
MELD_KIND_NP = _np["MELD_KIND"]
LAYOFF_NP = _np["LAYOFF"]
JOKER_REPL_NP = _np["JOKER_REPL"]
PENALTY_NP = _np["PENALTY"]
KIND_COUNT_NP = _np["KIND_COUNT"]
WIN_SUIT_NP, WIN_START_NP, WIN_LEN_NP = _np["WIN_SUIT"], _np["WIN_START"], _np["WIN_LEN"]
WIN_CELLS_NP, PAT_ID_NP, SET_IDS_NP = _np["WIN_CELLS"], _np["PAT_ID"], _np["SET_IDS"]
NUM_MELDS = int(MELD_CARDS_NP.shape[0])
NUM_WINDOWS = int(WIN_SUIT_NP.shape[0])
NUM_SETS = int(SET_IDS_NP.shape[0])


def as_jax():
    """The tables as jnp arrays (imported lazily to keep host tools cheap)."""
    import jax.numpy as jnp
    return dict(
        MELD_CARDS=jnp.asarray(MELD_CARDS_NP),
        MELD_VALUE=jnp.asarray(MELD_VALUE_NP),
        MELD_SIZE=jnp.asarray(MELD_SIZE_NP.astype(np.int32)),
        MELD_KIND=jnp.asarray(MELD_KIND_NP),
        LAYOFF=jnp.asarray(LAYOFF_NP),
        JOKER_REPL=jnp.asarray(JOKER_REPL_NP.astype(bool)),
        PENALTY=jnp.asarray(PENALTY_NP),
        KIND_COUNT=jnp.asarray(KIND_COUNT_NP.astype(np.int32)),
        WIN_SUIT=jnp.asarray(WIN_SUIT_NP), WIN_START=jnp.asarray(WIN_START_NP),
        WIN_LEN=jnp.asarray(WIN_LEN_NP), WIN_CELLS=jnp.asarray(WIN_CELLS_NP),
        PAT_ID=jnp.asarray(PAT_ID_NP), SET_IDS=jnp.asarray(SET_IDS_NP),
    )


if __name__ == "__main__":
    _build_with_engine()
    print(f"built {NUM_MELDS} meld types ({NUM_WINDOWS} run windows, {NUM_SETS} sets) -> {_CACHE}")
