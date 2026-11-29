# Evaluation and analysis tools

Command-line tools live in [`JAX/scripts/`](../JAX/scripts). Run them from the repo root. They
use 3-player tables unless `NUM_PLAYERS=4` is set:

```bash
NUM_PLAYERS=4 python JAX/scripts/eval/match_eval.py JAX/checkpoints/4p/4p_main_latest.pkl --heur
```

Scripts that take a run name (instead of a `.pkl` path) look for it in
`JAX/checkpoints/<P>p/`. All of them run on a GPU or the CPU; on the CPU use small batches.

## Measures

| Measure | Meaning |
|---|---|
| win rate | share of hands (or matches) the agent wins; ties are shared |
| fair share | the win rate of an equal player: 1/3 at 3 players, 1/4 at 4 |
| edge | mean opponent penalty minus the agent's penalty per hand; above 0 means the agent gains points |
| placement | rank at the end of a match, from +1 (first) to -1 (last) |

Card luck is large in 51, so the scripts seat-randomize, reuse the same deals for every
candidate where possible, and default to thousands of games. Judge agents on full 11-hand
matches: an agent can win more single hands and still lose more points.

## `eval/`: how strong is an agent

| Script | What it does |
|---|---|
| `eval_heuristics.py RUN [--match]` | win rate against each heuristic bot, single hands or full matches |
| `match_eval.py CAND.pkl [--opp REF.pkl \| --heur]` | full matches: the candidate in one seat, copies of the opponent in the rest |
| `h2h_eval.py REF.pkl CAND.pkl ...` | single-hand head-to-head on shared deals |
| `league_eval.py NAME=CKPT.pkl ... [--heur]` | mixed tables: every match seats different agents from a pool, and every agent gets a score |
| `pick_best.py RUN it1 it2 ...` | re-evaluates several checkpoints of one run against all bots to pick the best |

## `diag/`: how does it play

| Script | What it shows |
|---|---|
| `summarize_runs.py [3p/RUN ...]` | text version of the dashboard for one or all runs |
| `analyze_log.py LOG.jsonl` | trends from a run's metrics log |
| `decode_games.py GAMES.jsonl [--print N]` | logged games as readable moves, plus behaviour statistics |
| `finish_diag.py RUN` | finish types and opening style |
| `double_diag.py RUN` | whether the agent's doubles are backed by pairs and actually finish |
| `dumb_double_rate.py A.pkl ...` | how often it goes double in reaction to another double without using it |
| `loss_breakdown.py CKPT` | where the points are lost, split by who finished and how |

## `research/`: one-question experiments

Each answers one question with a paired comparison: the same deals are played twice, once with
a change and once without, so the difference has little noise.

| Script | Question |
|---|---|
| `wait_ev.py CKPT` | is staying closed for an elden worth more than opening right away? |
| `chase_ev.py CKPT` | is a hand-written "chase the big hand" rule worth points? |
| `temp_ev.py CKPT` | does the agent play better with a lower sampling temperature? |
| `stop_solver.py CKPT OUT.npz` | samples stop-or-hold decisions for the gain model |
| `fit_stop_model.py OUT.json SAMPLES.npz ...` | fits the gain model the recipes use |
| `soup.py OUT.pkl A.pkl:w B.pkl:w` | averages the weights of several checkpoints from one run |
| `smoke_pairs.py` | checks the near-finish curriculum deals |
