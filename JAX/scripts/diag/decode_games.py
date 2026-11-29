"""Analyze logged self-play games ({run}_games.jsonl from training).

    python JAX/scripts/diag/decode_games.py JAX/checkpoints/3p/RUN_games.jsonl [--print N]

Prints per-iteration behaviour stats (finish-type mix, game length, declare-double / pairs-open
/ layoff rates) and, with --print N, N sample games as readable move sequences.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/
from ellibir_jax import action as A          # noqa: E402
from ellibir_jax.tables import K             # noqa: E402

try:
    from engine.cards import Card
    LABEL = lambda c: Card.from_index(c).label
except Exception:
    LABEL = lambda c: f"#{c}"

FT = {0: "normal", 1: "elden", 2: "elden+jk", 3: "tur"}
SIMPLE = {A.A_DRAW: "draw", A.A_TAKE_DISCARD: "take-discard", A.A_DECLARE_DOUBLE: "DECLARE-DOUBLE",
          A.A_DECLARE_TUR: "DECLARE-TUR", A.A_REVEAL_GOSTERGE: "reveal-gosterge",
          A.A_ALLOW: "allow", A.A_BLOCK: "BLOCK", A.A_COUNTER: "COUNTER", A.A_DECLINE: "decline"}


def describe(a):
    if a in SIMPLE:
        return SIMPLE[a]
    if A.is_play(a):
        return f"PLAY slot {a - A.PLAY_BASE}"
    if A.is_layoff(a):
        return f"layoff {LABEL(a - A.LAYOFF_BASE)}"
    if A.is_discard(a):
        return f"discard {LABEL(a - A.DISCARD_BASE)}"
    return f"a{a}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    nprint = int(sys.argv[sys.argv.index("--print") + 1]) if "--print" in sys.argv else 0
    games = [json.loads(l) for l in open(path)]
    print(f"{len(games)} games in {path}\n")

    by_it = defaultdict(list)
    for g in games:
        by_it[g["it"]].append(g)
    hdr = f"{'iter':>6} {'games':>6} {'len':>5} {'fin%':>5} {'elden%':>6} {'decl/g':>7} {'popen/g':>7} {'layoff/g':>8}"
    print(hdr)
    for it in sorted(by_it):
        gs = by_it[it]
        n = len(gs)
        comp = [g for g in gs if g["completed"] and g["finisher"] >= 0]
        avglen = sum(len(g["moves"]) for g in gs) / n
        finrate = len(comp) / n
        elden = sum(1 for g in comp if g["finish_type"] >= 1) / max(len(comp), 1)
        decl = sum(sum(1 for _, a in g["moves"] if a in (A.A_DECLARE_DOUBLE, A.A_BLOCK, A.A_COUNTER)) for g in gs) / n
        popen = sum(sum(1 for _, a in g["moves"] if A.is_play(a)) for g in gs) / n   # laydowns
        lay = sum(sum(1 for _, a in g["moves"] if A.is_layoff(a)) for g in gs) / n
        print(f"{it:6d} {n:6d} {avglen:5.0f} {finrate*100:4.0f}% {elden*100:5.0f}% "
              f"{decl:7.2f} {popen:7.2f} {lay:8.2f}")

    for g in games[:nprint]:
        who = "exhausted" if g["finisher"] < 0 else f"P{g['finisher']} {FT.get(g['finish_type'])}"
        print(f"\n--- it{g['it']} | {who} | scores {g['score']} | {len(g['moves'])} moves ---")
        print(" ".join(f"P{s}:{describe(a)}" for s, a in g["moves"]))


if __name__ == "__main__":
    main()
