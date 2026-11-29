# Documentation

| Page | Read it for |
|---|---|
| [How 51 is played](game_rules.md) | the game for newcomers, and every Turkish term the project uses |
| [The environment](environment.md) | the API: usage, specs, state, actions, observation, rewards |
| [How the environment is built](design.md) | meld tables, laydown candidates, the exact go-out search, the step function, performance and tests |
| [Training](training.md) | the PPO setup, opponents, rewards, curricula, the 3- and 4-player recipes, and adding outside agents |
| [Evaluation and analysis tools](evaluation.md) | the scripts for measuring and understanding agents |
| [Web GUI and dashboard](web_gui.md) | playing against agents, switching between 3 and 4 players, and following a training run |

## The project in one page

**The game as arrays.** Every possible meld type (9,945 of them) is listed once, in advance, as
constant arrays. Checking a meld, laying off a card or scoring a hand becomes array lookups and
reductions, so a whole turn is a pure function with fixed shapes. That function compiles once
with `jax.jit` and runs thousands of games side by side with `jax.vmap`.

**Whole laydowns as actions.** Instead of placing cards one at a time, the environment lists up
to 16 complete laydowns at every decision, and an exact search guarantees that a possible
go-out is always among them. The agent picks one by scoring each option's features. Together
with draw, take, discard and lay-off actions this gives 131 actions in total.

**The agent.** PPO with a policy that sees only public information and a value network that
also sees the hidden cards. It trains on full 11-hand matches against itself, snapshots of
itself and five hand-written bots, with rewards built around match placement and curricula
that make rare, high-value finishes common enough to learn.

**The tools.** Recipes for 3- and 4-player training, evaluation scripts built on paired
comparisons, and a web GUI for playing against the agents and watching training live.
