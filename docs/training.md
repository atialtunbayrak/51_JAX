# Training

The agents are trained with PPO, written from scratch in plain JAX and [optax](https://github.com/google-deepmind/optax).
As in PureJaxRL, the whole loop (playing games, computing advantages, the PPO update) runs on
the GPU inside compiled functions; Python only schedules iterations, writes logs and saves
checkpoints. The code is in [`JAX/ellibir_jax/train/`](../JAX/ellibir_jax/train).

## Requirements

* A CUDA GPU with **12 GB of VRAM**. Batch size, network size and trajectory storage are tuned
  to fit it: observations are stored as bfloat16, and the trajectory buffers are handed over
  to the update so their memory is reused.
* Linux or WSL2 with `jax[cuda12]`, and bash for the launch scripts.
* 16 GB of RAM. Training ran with about 15 GB available inside WSL2.

One iteration (512 games x 512 steps, then the update) takes about 35 seconds on a 12 GB
laptop GPU, so a 1,500-iteration recipe runs for about 15 hours.

## Running

```bash
JAX/runs/3p/train.sh                 # 3-player recipe, 1,500 iterations, run name 3p_main
JAX/runs/4p/train.sh 2000            # 4-player recipe, 2,000 iterations
RUN_NAME=try2 JAX/runs/3p/train.sh   # another run name
JAX/runs/run.sh my_run --num_players 4 --iterations 400   # any Config field as --field value
```

| Path | Content |
|---|---|
| `JAX/runs/3p/`, `JAX/runs/4p/` | the recipe (`train.sh`) and the fitted stop-or-hold model for that table size |
| `JAX/runs/run.sh` | start one run in the foreground |
| `JAX/runs/run_resilient.sh` | the same, but after a crash it trims the log back to the last checkpoint and resumes (the recipes use it) |
| `JAX/checkpoints/3p/`, `JAX/checkpoints/4p/` | everything a run writes (created on first use, not in git) |

A run named `NAME` writes to `JAX/checkpoints/<P>p/`:

* `NAME_step000025.pkl`, ... every 25 iterations, and `NAME_latest.pkl`
* `NAME_log.jsonl`, one JSON line per iteration (losses, evaluations, playstyle statistics)
* `NAME_games.jsonl`, sample games for `scripts/diag/decode_games.py`
* `NAME.out`, the trainer's console output

The web GUI's `/dashboard` reads these files live (see [web GUI](web_gui.md)). To continue a
stopped run, start the same command again: `run_resilient.sh` resumes from the latest
checkpoint. With `run.sh`, pass `--resume JAX/checkpoints/3p/NAME_latest.pkl`.

## Network

| | Recipe size | Input |
|---|---|---|
| Policy | residual MLP, 6 layers of 1,280 (LayerNorm, ReLU) | public block only |
| Fixed-action head | linear, 115 logits | policy embedding |
| Slot scorer | shared, 320 wide | policy embedding + each slot's 69 features |
| Value | residual MLP, 4 layers of 960 | public block + privileged block |

That is 14.4M parameters at 3 players and 15.1M at 4. The policy is masked to legal actions
before sampling. Only the value network sees the opponents' hands and the stock (an asymmetric
actor-critic). The critic is only used during training, so the policy still plays from public
information.

## PPO setup

| Setting | Recipe value |
|---|---|
| Rollout | 512 games x 512 steps per iteration |
| Advantages | GAE, gamma 1.0, lambda 0.95 |
| Update | 2 epochs x 32 minibatches, clip 0.2, value clip 0.2, gradient norm 0.5 |
| Optimizer | Adam, learning rate 2.5e-4 with a 10-iteration warm-up, then linear decay to 0 |
| Entropy bonus | 0.015, annealed to 0.003 |
| Trust region | the update stops early once the KL divergence passes 1.5 x 0.03 |

The log-ratio is clamped before it is exponentiated, and minibatches with non-finite values are
skipped. Without this, very confident policies produced NaN gradients.

## Opponents

Training plays full 11-hand matches. When a match starts, every seat gets a type for the whole
match:

| Seat type | Share in the recipes |
|---|---|
| the learning policy | 40% |
| snapshots of this run (one added every 50 iterations, the last 8 kept) | 30% |
| heuristic bots | 30%, fading to 10% over the first 70% of the run |

In 10% of matches every opponent seat is drawn at random from all types, which mixes strong and
weak players at one table. Seats and the dealer are randomized.

The five heuristic bots in [`baselines.py`](../JAX/ellibir_jax/train/baselines.py):

| Bot | Plays |
|---|---|
| greedy-normal | opens as soon as it can, lays off, sheds high cards |
| greedy-double | goes double with 4 or more pairs |
| elden-normal | lays down only when it can go out in the same turn |
| elden-double | goes double and holds its pairs until it can go out |
| opportunistic-double | plays normal, but goes double or objects when it holds pairs |

**Adding an outside agent.** Any checkpoint trained for the same player count can join the
pool:

```bash
JAX/runs/3p/train.sh --frozen_opponent path/to/agent.pkl --mix_p_frozen 0.2 --mix_p_snap 0.1
```

Up to three outside agents are supported (`--frozen_opponent2`, `--frozen_opponent3`, each
with its own `--mix_p_frozen*` share). The heuristic bots get whatever share is left. A
checkpoint for the wrong player count is rejected at startup. Different network sizes are fine.

## Rewards

The raw reward is minus the penalty points at the end of a hand. Training adds to it:

* **Squashing.** The penalty becomes -ln(1 + penalty / 100), so a 1,600-point loss is worse
  than an 800-point one but does not swamp every other signal.
* **Match placement.** Every hand gets the change in a smooth estimate of the player's final
  placement, computed from the running scores and the hands left. Over a match this adds up to
  the actual placement, but each hand gets credit for the swing it caused.
* **Objective bonuses**, never annealed: a win bonus that grows with the penalty the finisher
  inflicts, extra bonuses for elden, elden with a joker and tur finishes, an extra charge for
  being caught without having opened, and a penalty for going double in reaction to another
  player's double without using it that turn.
* **Shaping**, multiplied by 1 for the first half of training and then annealed to 0, so the
  agent finishes training on the real objective: potentials for points shed, dead cards and
  distance to going out, plus small terms for wasting a lay-off, holding a joker after opening,
  feeding opponents useful discards and gösterge timing.

## Curricula

* **Big-finish deals.** In 25% of hands one seat is dealt a hand a few cards away from an elden,
  an elden with a joker, a tur or a double finish. The hand is arranged inside a real shuffle,
  so all 106 cards are still in play. Without this the agent almost never sees these rare,
  high-value finishes.
* **Near-finish deals** (`use_curriculum`, off in the recipes) start whole tables close to a
  finish and anneal to normal deals. Useful for a first run from scratch on a new rule set.

## Rare decisions

Some of the most valuable choices are rare, and plain PPO tends to lose them for good: once a
policy is very confident, the alternatives get almost no probability and therefore no gradient.
The trainer has a few targeted tools for this.

* **Stop or hold.** A closed player often chooses between a sure result now and a bigger one
  later: open now or keep building toward an elden, go out x2 now or wait for x4, go out x4 now
  or declare tur for x8. [`stopping.py`](../JAX/ellibir_jax/train/stopping.py) detects these
  positions. A gain model, fitted offline by playing each position both ways from the same deal
  (`scripts/research/stop_solver.py`, `fit_stop_model.py`), is added to the advantage of that
  decision as a hint, annealed to 0. A small exploration floor keeps the hold option alive where
  the model says it can pay. The fitted models are `JAX/runs/3p/stop_model.json` and
  `JAX/runs/4p/stop_model.json`.
* **Monte Carlo targets for tur.** After declaring tur, a long stretch of forced moves follows,
  and GAE built on the critic's estimates undervalued the declaration. Using the Monte Carlo
  return as its target fixed that (`--tur_mc_return`).
* **Exploration floors.** A minimum probability for going double (3 players), for going double
  only when holding at least 4 pairs (4 players), and for taking a useful discard (4 players).
  All are annealed to 0. A floor costs points when it forces bad moves, so each one is limited
  to positions where the action can actually pay.
* **Logit surgery and imitation** are available for experiments (`--surgery_step`,
  `--tur_bias_add`, `--chase_rule`, `--kick_coef`) and are off in the recipes.

## Evaluation during training

Every 25 iterations the log records the agent's win rate and points against random play, the
greedy-normal and greedy-double bots, its own first checkpoint (`vs_init`), the previous
evaluation's policy (`vs_prev`) and an optional fixed reference (`--h2h_ref`; the recipes use
the run's own iteration 300 once it exists). It also records playstyle statistics: finish
types, how often seats go double, deal-ins, and where the reward came from.

With 1,024 games the in-training numbers move by several points from one evaluation to the
next. Compare checkpoints with the scripts in [evaluation](evaluation.md), using 2,048 or more
games and full matches.

## Lessons learned

* An absolute reward (minus my own penalty) trained better than a zero-sum one, which weakened
  the drive to finish in symmetric self-play.
* Per-hand win rate and match score can disagree: waiting longer won more hands but lost points
  overall. Judge agents on full matches.
* An action that the policy stops sampling can disappear without any sign in the win rates.
  Track how often each action type is used as well as the results.
* Restarting a finished run straight at full learning rate was followed by a dip in strength,
  so every run starts with a short learning-rate warm-up.

All settings live in [`config.py`](../JAX/ellibir_jax/train/config.py).
