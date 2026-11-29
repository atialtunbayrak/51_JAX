# How the environment is built

A card game is awkward to write in JAX. JAX wants every array to have a fixed shape and every
branch to be decided inside the compiled program, while rummy rules are full of variable-size
searches: which melds can this hand make, can it go out, which cards can be laid off. This
page explains how `ellibir_jax` turns those searches into fixed-shape array code. For the API
itself see [the environment](environment.md).

## Meld tables

Instead of detecting melds with a loop at run time, every possible meld type is listed once, in
advance, and stored as constant arrays ([`tables.py`](../JAX/ellibir_jax/tables.py)). The
tables are built from the plain-Python game code in `engine/` on first use and cached to
`JAX/ellibir_jax/_tables_v3.npz`.

Meld types are structural: a run is (suit, window, which cells hold jokers) and a set is (rank,
suits, number of jokers). So ♠5 ♠6 + joker as 4-5-6 and as 5-6-7 are two different types, with
different points and different ends to lay off on. There are 9,945 types: 312 run windows
(including the full A-2-...-K-A run) with every joker placement, and 325 set types.

| Array | Shape | Meaning |
|---|---|---|
| `MELD_CARDS` | `[M, 53]` | cards each meld uses (counts, jokers included) |
| `MELD_VALUE` | `[M]` | points; a joker counts as the card it stands for |
| `MELD_SIZE` | `[M]` | number of cards |
| `MELD_KIND` | `[M]` | 0 = run, 1 = set |
| `LAYOFF` | `[M, 53]` | the meld type after laying off a card, or -1 |
| `JOKER_REPL` | `[M, 53]` | real cards that would free one of the meld's jokers |
| `PENALTY` | `[53]` | points of a card caught in hand |
| `WIN_*`, `PAT_ID`, `SET_IDS` | | run windows, joker patterns and set ids, used to find a hand's melds without scanning all M types |

Laying off a card is then a single table lookup, `LAYOFF[meld, card]`, and checking whether a
hand contains a meld is a comparison of two count vectors.

Joker swaps and joker lay-offs use two more tables in [`jokers.py`](../JAX/ellibir_jax/jokers.py)
(`SWAP`: the meld after a real card replaces a joker; `JLAY`: the meld after a joker is laid on
either end).

## Laydown candidates

Laying down is a single action. At every decision,
[`candidates.py`](../JAX/ellibir_jax/candidates.py) lists up to 16 complete laydowns:

1. find every meld the hand can form, from the run windows and set types;
2. take the strongest few (the taken discard first when it must be used) and combine them, 1 to
   4 at a time, rejecting combinations that need the same card twice;
3. keep a varied set: the go-out first, then the most points, the most cards, the most cards
   that also fit table melds, the cheapest opening, with and without jokers, and so on.

Doubles have their own generator (pairs plus at most one meld of 3 or 4 cards). Each slot gets
69 features (points, cards laid, whether it goes out, jokers used, ...), and the policy scores
slots by these features. This keeps the action space small (131 actions) while still offering
whole laydowns.

## Exact go-out search

Combining only the top melds can miss a go-out, especially one that needs lay-offs onto other
players' melds or a double's pairs. [`goout.py`](../JAX/ellibir_jax/goout.py) answers "can this
hand lay down everything but one card this turn?" exactly, and builds that laydown for slot 0.

It is a breadth-first search with a fixed-size frontier. Each level takes the lowest card still
in hand and branches on what it becomes: the start of a new meld, a lay-off onto a table meld,
part of a pair, or the final discard. States reached in different ways are merged by hash, and a
state is pruned as soon as one of its cards can no longer be used anywhere (a safe test, so a
real go-out is never pruned). The frontier holds 64 states, which covers real game positions; a
position that overflows is searched again with 1,024. The same search reports whether a hand is
a complete tur hand and exactly which cards would free its joker.

The search is costly, so the batched refresh first runs a cheap, exact pre-check and only
searches the positions that pass it, packed into a smaller batch.

## The step function

`EllibirEnv.step(state, action)` is `refresh(_transition(state, action))`:

* `_transition` first checks the action against the stored mask (`legalize`), then picks one of
  12 handlers with `jax.lax.switch` (draw, take, declare double, declare tur, show gösterge, the
  four objection answers, play a slot, lay off, discard). Branches inside use `lax.cond`, and
  updates are `.at[].set()` scatters. A terminated state passes through unchanged.
* Finishing is decided in the discard handler: it classifies the finish (normal, elden, elden
  with a joker, tur) and applies the scoring.
* `refresh` recomputes the laydown candidates, the legal mask and `current_player` for the new
  position.

No Python control flow depends on array values, so the whole step compiles once and runs under
`vmap` for any batch size.

## Rollouts and auto-reset

Fast rollouts call `_transition` for the whole batch, swap a fresh deal into every lane whose
hand ended (`wrappers.reset_terminated`), and then refresh the batch once. The mask is computed
exactly once per step, and the next action is always sampled from the mask of the live hand.
The rollout loop is a `jax.lax.scan`, so a whole rollout is one compiled call.

## Performance

`python JAX/run_demo.py` checks card conservation and then benchmarks random play at several
batch sizes. A "turn" counts a player's turn ending; an "env step" is one atomic action.

Measured on a 12 GB laptop GPU, 3 players, random play:

| Batch | env-steps/s | turns/s | hands/s |
|---|---|---|---|
| 128 | ~10,500 | ~5,100 | ~34 |
| 256 | ~13,600 | ~6,600 | ~45 |

Throughput still grows with the batch at these sizes, but memory sets the ceiling: the
benchmark's batch of 512 does not fit on a 12 GB card (a single buffer of the batched step
needs about 13 MB per game). Training runs 512 tables with its own collection loop, which deals
and analyses only the tables that need it. Earlier versions of the engine, before lay-offs,
doubles, tur and the exact go-out search were added, passed 1M env-steps/s at much larger
batches; the full rules are far heavier per step. When last profiled, the per-step meld-fit reductions over all 9,945 meld types
were the largest cost, so they are the first target for speeding it up.

## Validation

* **Scenario tests** build a specific position by hand and check each rule: lay-offs, double
  openings including joker pairs, the objection contest, tur, the gösterge swap, joker swaps,
  işlek discards and the scoring multipliers.
* **Card conservation:** a jitted sweep over thousands of random games checks that every state
  holds exactly 106 cards. The demo also plays one game step by step on the host and checks it
  after every action.
* **Legal play:** batched sweeps check that no policy, random or heuristic, ever produces an
  action outside the mask.
* **Two implementations:** the meld tables come from the plain-Python implementation in
  `engine/`, which has its own scenario tests.

```bash
python -m JAX.tests.test_jax_rules
python JAX/tests/test_elden_and_joker_gosterge.py
python JAX/tests/test_exploration_floors.py
python JAX/tests/test_double_penalty_and_bots.py
python -m engine.tests.test_rules
python -m engine.tests.test_elden_and_joker_gosterge
```

Run JAX code jitted. Stepping full games un-jitted on the host is around 1000 times slower.
