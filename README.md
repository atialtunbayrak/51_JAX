# 51_JAX

## A GPU-accelerated 51 simulator in [JAX](https://github.com/jax-ml/jax), with PPO agent training

A vectorized JAX implementation of 51 (Elli Bir, "fifty-one"), a Turkish rummy card game, built
to simulate thousands of games in parallel for training reinforcement learning agents. The
repository also contains the PPO training code that works with the environment and has produced
fairly strong agents, and a web GUI and dashboard for playing against agents and watching them
train. I built it as a personal project to learn PPO and JAX environments.

All the game's features are implemented; the rules are
[described on my website](https://51oyna.net/rules) dedicated to the game, and summarized in
[docs/game_rules.md](docs/game_rules.md). Both 3- and 4-player games are supported, by the
environment and by training.

The bots can be tried by playing on the website and choosing a difficulty. Easy and Normal use
hand-written rules; Hard and Extreme use agents trained with this project (Extreme plays at
3-player tables only).

## Installation

Python 3.12. JAX runs on the CPU on Linux, macOS and Windows; the GPU needs Linux or WSL2 with
`jax[cuda12]`. The training scripts are bash, so on Windows train inside WSL2.

The setup uses [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 if you don't
have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh                                    # Linux, macOS, WSL2
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows
```

From the repo root, create the environment and install the requirements:

```bash
uv venv --python 3.12
uv pip install -r requirements.txt                   # CPU
uv pip install -r requirements.txt "jax[cuda12]"     # NVIDIA GPU (Linux / WSL2)
```

Then activate it with `source .venv/bin/activate` (Linux, macOS, WSL2) or
`.venv\Scripts\activate` (Windows) before running the commands below.

A Windows environment can't be used from WSL2. If you run the GUI on Windows and train in WSL2
from the same folder, give WSL2 its own environment and point the training scripts at it:

```bash
uv venv .venv-wsl --python 3.12
uv pip install --python .venv-wsl/bin/python -r requirements.txt "jax[cuda12]"
PYTHON=.venv-wsl/bin/python JAX/runs/3p/train.sh
```

## Running the environment

```bash
python JAX/run_demo.py
```

The demo plays one game step by step and checks that all 106 cards are accounted for after
every action, then plays random games in large batches and reports the speed on the current
device:

```
                  env-steps/s    turns/s    hands/s
batch 128           ~10,500       ~5,100        ~34
batch 256           ~13,600       ~6,600        ~45
```

(3 players, random play, a 12 GB laptop GPU.) Throughput still grows with the batch, but on a
12 GB card the benchmark's batch of 512 runs out of memory, so 256 is the largest measured.
Training does run 512 tables at once; a training iteration (512 tables x 512 steps plus the PPO
update) takes about 35 seconds.

## Running the agents

The repository ships without trained agents. They are published on Hugging Face at
[Atia25/51-jax-agents](https://huggingface.co/Atia25/51-jax-agents), in the same folder
layout as `JAX/checkpoints/`, so downloading the whole repository into that folder puts every
agent where the GUI and the scripts look for it:

```bash
uv pip install huggingface_hub
hf download Atia25/51-jax-agents --local-dir JAX/checkpoints
```

or from Python:

```python
from huggingface_hub import snapshot_download
snapshot_download("Atia25/51-jax-agents", local_dir="JAX/checkpoints")
```

This gives:

```
JAX/checkpoints/
  3p/NAME_latest.pkl      3-player agents
  4p/NAME_latest.pkl      4-player agents
```

An agent only fits the table size it was trained for, so keep 3-player files in `3p/` and
4-player files in `4p/`. If you download single files by hand, put them there under a name
ending in `_latest.pkl`. Then:

```bash
# play against them: choose 3 or 4 players in the GUI and pick the agent as the opponent
python -m engine.web.app

# measure one against the heuristic bots over full 11-hand matches (NUM_PLAYERS=4 for 4p agents)
python JAX/scripts/eval/match_eval.py JAX/checkpoints/3p/NAME_latest.pkl --heur

# train a new agent with it in the opponent pool
JAX/runs/3p/train.sh --frozen_opponent JAX/checkpoints/3p/NAME_latest.pkl --mix_p_frozen 0.2 --mix_p_snap 0.1
```

The GUI runs agents on the CPU, so no GPU is needed to play against them. Checkpoints are Python
pickle files, which can run code when they are loaded, so only load files from this project's
Hugging Face repository.

## Training and the dashboard

The agents were trained on a 12 GB consumer GPU, and the training settings are tuned for it. A
system with at least 16 GB of RAM and 12 GB of VRAM should be enough.

```bash
JAX/runs/3p/train.sh                     # 3-player agent from scratch
JAX/runs/4p/train.sh                     # 4-player agent from scratch
JAX/runs/run.sh RUN_NAME --num_players 3 --iterations 400   # any Config field as --field value

python -m engine.web.app                 # web GUI and dashboard on http://127.0.0.1:5051
```

Each run writes its checkpoints, metrics log and console output to `JAX/checkpoints/3p/` or
`JAX/checkpoints/4p/`. The dashboard at `/dashboard` shows live training statistics and
playstyle summaries. The GUI has a 3 / 4 player switch and only lists agents trained for the
chosen table size. More in [docs/training.md](docs/training.md) and
[docs/web_gui.md](docs/web_gui.md).

![The training dashboard: latest evaluation, finish types and playstyle over a 1,500-iteration run](docs/images/dashboard.png)

## How the Project Works

The hard part of a card game in JAX is the meld logic, which is naturally a search over
variable-size combinations. Here every possible meld type (9,945 of them) is listed once, in
advance, as constant arrays, so checking melds, laying off cards and scoring become array
lookups. The whole game step is then a pure function over fixed-shape arrays that compiles once
and runs thousands of games at a time. The state and API use the same format as Pgx (see below).

Laying down cards is formulated as a single action. At every decision the environment lists up to 16 complete
laydowns and an exact search makes sure a possible go-out is always one of them. The agent
scores each option by its features.

The agents are trained with PPO, implemented from scratch so that playing, advantage estimation
and updates all run on the GPU. The policy sees only public information, and a separate value
network also sees the hidden cards during training. Agents train on full 11-hand matches
against themselves, earlier snapshots and hand-written bots.

## Documentation

* [How 51 is played](docs/game_rules.md), [Website Version](51oyna.net/rules)
* [The environment](docs/environment.md): API, specs, actions, observation
* [How the environment is built](docs/design.md): meld tables, go-out search, performance, tests
* [Training](docs/training.md): PPO setup, opponents, rewards, recipes
* [Evaluation and analysis tools](docs/evaluation.md)
* [Web GUI and dashboard](docs/web_gui.md)

## Repository layout

```
JAX/
  ellibir_jax/         the JAX environment
    train/             PPO: networks, opponents, rewards, evaluation, config
  runs/                launch scripts; 3p/ and 4p/ training recipes
  scripts/             eval/, diag/ and research/ command-line tools
  tests/               rule and training tests
  run_demo.py          correctness check and benchmark
  run_train.py         training entry point
engine/                plain-Python version of the game (builds the meld tables) and the web GUI
docs/                  documentation
```

## See also and inspirations

Many of the approaches and optimizations were inspired by JAX and reinforcement learning
projects for Japanese mahjong and other card games, which have similar complexity to 51 and also
ask agents to make many kinds of decisions.

* [Pgx](https://github.com/sotetsuk/pgx): game environments in JAX; this project uses the same state and API format
* [mahjax](https://github.com/nissymori/mahjax): a JAX environment for Japanese mahjong
* [DouZero](https://github.com/kwai/DouZero): an AI for the card game Dou Dizhu, which scores moves by their features
* [Mortal](https://github.com/Equim-chan/Mortal): an AI for Japanese mahjong
* [PureJaxRL](https://github.com/luchris429/purejaxrl): reinforcement learning that runs entirely on the GPU in JAX

## AI Disclosure

The web dasboard and gui were written fully with AI, and other parts as engine and training scripts were assisted by AI.

## License

[MIT](LICENSE)
