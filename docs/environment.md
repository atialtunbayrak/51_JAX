# The environment

`ellibir_jax` is 51 written as a pure JAX function over fixed-shape arrays. `init`, `step` and
the legal-action mask run under `jax.jit` and `jax.vmap`, so thousands of games advance in one
compiled call. The API follows the same format as Pgx, a collection of JAX game environments:
a `State` pytree with `current_player`, `legal_action_mask`, `rewards` and `terminated`.

New to the game? Read [How 51 is played](game_rules.md) first.

## Usage

Run from the repo root with `JAX/` on the Python path.

```python
import sys; sys.path.insert(0, "JAX")
import jax
import jax.numpy as jnp
from ellibir_jax.env import EllibirEnv

env = EllibirEnv(num_players=3)                     # 3 or 4
init = jax.jit(jax.vmap(env.init))
step = jax.jit(jax.vmap(env.step))

key = jax.random.PRNGKey(0)
state = init(jax.random.split(key, 256))            # 256 games at once
for _ in range(200):
    key, sub = jax.random.split(key)
    logits = jnp.where(state.legal_action_mask, 0.0, -jnp.inf)
    action = jax.random.categorical(sub, logits)    # a random legal action in every game
    state = step(state, action)

print(state.terminated.mean(), state.rewards[:4])
```

A finished game stays finished: `step` returns a terminated state unchanged. For endless
training rollouts, `wrappers.reset_terminated` swaps a fresh deal into every finished lane.

## Specs

| | 3 players | 4 players |
|---|---|---|
| Actions | 131 | 131 |
| Observation | 2,489 floats | 2,821 floats |
| of which public / candidates / privileged | 1,173 / 1,104 / 212 | 1,452 / 1,104 / 265 |
| Stock after the deal | 63 cards | 49 cards |
| Episode | one hand | one hand |
| Reward | minus the penalty points at hand end, 0 for the finisher | same |

The observation size depends on the player count, so an agent trained for one table size
cannot play at the other.

## State

The standard fields come first:

| Field | Meaning |
|---|---|
| `current_player` | the seat whose decision it is (it moves to the discarder and back during an objection) |
| `legal_action_mask` | bool `[131]`, computed once per step and stored in the state |
| `rewards` | float `[P]`, non-zero only on the step that ends a hand |
| `terminated` | the hand is over |
| `truncated` | always False; rollouts cap their own length |
| `step_count` | atomic steps so far |

The rest is the game: hands as `[P, 53]` count vectors (52 card kinds plus the joker), the
shuffled deck with a draw pointer, the discard pile and who threw each card, table melds as ids
into the meld tables, pairs, the baraj, flags for opening, doubles, tur and the gösterge, the
objection contest, the running match score, and the laydown candidates (`cand_*`) described
below.

## Actions

One flat discrete space of 131 actions:

| Index | Action | Notes |
|---|---|---|
| 0 | draw | top card of the stock |
| 1 | take discard | may start an objection |
| 2 | declare double | raises the baraj to at least 101 |
| 3 | declare tur | discards the spare joker; the hand freezes |
| 4 | show gösterge | only before your first stock draw |
| 5 to 8 | allow / object / counter / give up | the four answers in an objection |
| 9 to 24 | play slot i | lay down candidate i (see below) |
| 25 to 77 | lay off card c | onto a table meld; the target is picked automatically |
| 78 to 130 | discard card c | ends the turn, and may end the hand |

**Laydown slots.** Laying down is one action. At every decision the environment lists up to 16
complete laydowns (an opening, extra melds, a double's pairs, a go-out, a tur finish) and stores
them with their features. Slot 0 is the exact go-out whenever the hand can go out this turn. A
slot means something different in every position, so a policy should score slots by their
features (see [design](design.md#laydown-candidates)).

**The mask is enforced.** If an action outside `legal_action_mask` is passed in, the
environment plays the lowest-index legal action instead.

## Observation

`env.observe(state, seat)` returns one flat vector from `seat`'s point of view. Seats are
ordered from the observer: slot 0 is the observer, then the other seats in turn order, so the
player whose discards you can take is always the last slot. `observation.obs_dims(P)` gives the
block sizes. K = 53 card kinds, P = players, S = 16 slots.

**Public block** (policy and critic):

| Part | Size | Content |
|---|---|---|
| my hand | 2K | binary planes for "at least one copy" and "two copies" |
| cards seen elsewhere | 2K | discards, table melds and pairs, cards known to be in an opponent's hand, the gösterge |
| discards per seat | PK | who threw what |
| last discard per seat | PK + P | each seat's latest discard, and whether it was the card they had just drawn or taken |
| melds, pairs, known cards | 3PK | per seat |
| my gösterge twin | K | which of my cards matches the gösterge |
| card I must use | K | a discard I took and have not placed yet |
| per-seat status | 10P | opened, double, hand size, pairs, melds, pickups as a double, showed the gösterge, declared tur, starter, turns |
| objection | 3 + 2P | stage, who is asking, who objected |
| look-ahead | 9 | best opening points, can open, can open with the top discard, points short of the baraj, pairs now and with the top discard, işlek counts, can go out this turn |
| scalars | 4 | stock size, baraj, phase, took a discard |
| match | P + 2 | my match score, gaps to each opponent and to the leader, hands left |

**Candidate block** (policy only): S x 69 features, one row per laydown slot (zeros when it is
not my decision).

**Privileged block** (critic only): the opponents' hands and the stock contents, (P - 1)K + 2K.
The policy never sees it; it only helps the value function during training.

## Rewards and termination

A hand ends when a player discards their last card, or when the stock runs out. On that step
`rewards[p]` is minus the penalty seat `p` pays (0 for the finisher) and `terminated` becomes
True. Scoring follows [the rules](game_rules.md#scoring): opened losers pay their cards, closed
losers pay 100, times the finish multiplier and the double multipliers.

Training reshapes this raw reward (see [training](training.md#rewards)).

## Match play

A match is 11 hands. The environment plays one hand at a time; the training collectors carry
the running score into each new hand (`match_score`, `hands_left`), so the observation always
includes the match situation. Outside match play these are 0 and 11.
