# Web GUI and training dashboard

```bash
python -m engine.web.app        # then open http://127.0.0.1:5051
```

The GUI runs agents on the CPU, so it can stay open next to a training run without competing
for the GPU. The first game with a trained agent waits while JAX compiles it (up to a couple of
minutes on the CPU); after that moves are quick.

## Modes

| Tab | What you get |
|---|---|
| Play vs agent | you play seat P0 against agents; their hands are hidden |
| Play match | a full 11-hand match against agents, with a running score sheet |
| Watch agents | an agent plays every seat with all hands visible; step through the moves and see what the agent observes |
| Feature demo | 34 hand-built positions, one per rule (melds, doubles, objections, tur, jokers, the gösterge, ...), at a 3-player table |
| Rules sandbox | drive any seat by hand with every hand visible, at 2 to 4 players; random moves and a hand editor for setting up tests |

"Show opponent moves" replays the agents' moves one at a time, with an adjustable delay.

## Choosing 3 or 4 players

The Play, Match and Watch tabs have a **Players** selector. The opponent list then shows only
agents that fit that table size:

1. trained runs from `JAX/checkpoints/3p/` or `JAX/checkpoints/4p/` (each run's
   `NAME_latest.pkl`), with the run named in that folder's `BEST.txt` first, then newest first;
2. the five heuristic bots, which play at either size.

An agent's observation size depends on the player count, so a checkpoint in the wrong folder is
refused with a message rather than loaded.

**Using a downloaded agent:** put it in the right folder as `NAME_latest.pkl`, for example
`JAX/checkpoints/3p/strong_latest.pkl`, and reload the page. Write `NAME` into that folder's
`BEST.txt` to list it first.

## Training dashboard

`http://127.0.0.1:5051/dashboard` follows the runs in `JAX/checkpoints/3p/` and
`JAX/checkpoints/4p/` (listed as `3p/NAME` and `4p/NAME`; a dot marks a run that is still
writing). It refreshes every 30 seconds.

| Section | Shows |
|---|---|
| Overview | iteration, win rates against the bots, finish rate, points per lost hand, how often seats go double |
| Playstyle | how hands end, routes per seat, deal-ins, which mechanics the agent uses, hand length, and how often big-finish practice hands are converted |
| Rewards | the average reward per source (result, shaping terms, bonuses) |
| Strength | win rate, penalty, points per lost hand and finish rate against each evaluation opponent, plus a comparison across runs |
| Learning | entropy, KL, clip fraction, value loss and laydowns per 1,000 decisions |
| Output | the last lines of the trainer's console output |

`python JAX/scripts/diag/summarize_runs.py` prints the same summary in the terminal.
