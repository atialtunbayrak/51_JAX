"""Policy and value networks in plain JAX, plus masked-categorical helpers.

The observation is [base | candidates | privileged].

* Policy: a residual LayerNorm-ReLU MLP over `base`. Fixed actions get logits from a linear
  head; each PLAY slot gets its logit from one shared scorer over (state embedding, slot
  features), so similar laydowns share what is learned.
* Value: a separate residual MLP over `base` + `privileged` (opponents' hands, the stock). Only
  the critic sees hidden cards; the policy plays from public information.

Params are {"actor": ..., "critic": ...}; layer sizes are read from the parameter shapes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..action import NUM_ACTIONS, NUM_FIXED, PLAY_BASE, N_SLOTS

NEG_INF = -1e9


# --------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------- #
def _trunk(key, din, hidden):
    ortho = jax.nn.initializers.orthogonal
    sizes = [din, *hidden]
    keys = jax.random.split(key, len(hidden))
    return [(ortho(jnp.sqrt(2.0))(k, (a, b)), jnp.zeros((b,)), jnp.ones((b,)), jnp.zeros((b,)))
            for k, a, b in zip(keys, sizes[:-1], sizes[1:])]


def init_params(key: jax.Array, dims: dict, hidden=(1024,) * 6, critic_hidden=(768,) * 4,
                score_dim: int = 256) -> dict:
    """`dims` = observation.obs_dims(P): {"base", "cand", "cand_feat", "priv"}."""
    ortho = jax.nn.initializers.orthogonal
    ka, kc, kf, kh, ks, kw, kv = jax.random.split(key, 7)
    H = hidden[-1]
    actor = {
        "trunk": _trunk(ka, dims["base"], hidden),
        "fixed": (ortho(0.01)(kf, (H, NUM_FIXED)), jnp.zeros((NUM_FIXED,))),
        "score": {"wh": ortho(1.0)(kh, (H, score_dim)),
                  "wc": ortho(1.0)(ks, (dims["cand_feat"], score_dim)),
                  "b": jnp.zeros((score_dim,)),
                  "w2": ortho(0.01)(kw, (score_dim, 1)), "b2": jnp.zeros((1,))},
    }
    critic = {"trunk": _trunk(kc, dims["base"] + dims["priv"], critic_hidden),
              "out": (ortho(1.0)(kv, (critic_hidden[-1], 1)), jnp.zeros((1,)))}
    return {"actor": actor, "critic": critic}


def n_params(params) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


def _layernorm(x, g, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * g + beta


def _mlp(trunk, x):
    for (w, b, g, beta) in trunk:
        h = jax.nn.relu(_layernorm(x @ w + b, g, beta))
        x = h + x if h.shape[-1] == x.shape[-1] else h        # residual on constant-width layers
    return x


def split_obs(params: dict, obs: jax.Array):
    """obs -> (base, candidates [..., S, F], privileged), sizes read off the param shapes."""
    nb = params["actor"]["trunk"][0][0].shape[0]
    nf = params["actor"]["score"]["wc"].shape[0]
    nc = N_SLOTS * nf
    base = obs[..., :nb]
    cand = obs[..., nb:nb + nc].reshape(obs.shape[:-1] + (N_SLOTS, nf))
    priv = obs[..., nb + nc:]
    return base, cand, priv


def forward(params: dict, obs: jax.Array):
    """obs [..., obs_dim] -> (logits [..., NUM_ACTIONS], value [...]). bf16 obs are accepted."""
    obs = obs.astype(jnp.float32)
    base, cand, priv = split_obs(params, obs)
    a = params["actor"]
    h = _mlp(a["trunk"], base)
    fw, fb = a["fixed"]
    fixed = h @ fw + fb                                        # [..., NUM_FIXED]
    sc = a["score"]
    z = jax.nn.relu((h @ sc["wh"])[..., None, :] + cand @ sc["wc"] + sc["b"])
    slot = (z @ sc["w2"])[..., 0] + sc["b2"][0]                # [..., S]
    logits = jnp.concatenate([fixed[..., :PLAY_BASE], slot, fixed[..., PLAY_BASE:]], axis=-1)
    c = params["critic"]
    v = _mlp(c["trunk"], jnp.concatenate([base, priv], axis=-1))
    vw, vb = c["out"]
    return logits, (v @ vw + vb)[..., 0]


# --------------------------------------------------------------------------- #
# masked categorical
# --------------------------------------------------------------------------- #
def _masked(logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask, logits, NEG_INF)


def sample(key: jax.Array, logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jax.random.categorical(key, _masked(logits, mask)).astype(jnp.int32)


def log_prob(logits: jax.Array, mask: jax.Array, action: jax.Array) -> jax.Array:
    ml = _masked(logits, mask)
    logp = ml - jax.nn.logsumexp(ml, axis=-1, keepdims=True)
    return jnp.take_along_axis(logp, action[..., None], axis=-1)[..., 0]


def entropy(logits: jax.Array, mask: jax.Array) -> jax.Array:
    ml = _masked(logits, mask)
    logp = ml - jax.nn.logsumexp(ml, axis=-1, keepdims=True)
    p = jnp.exp(logp)
    return -jnp.where(mask, p * logp, 0.0).sum(axis=-1)


def greedy(logits: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.argmax(_masked(logits, mask), axis=-1).astype(jnp.int32)


assert NUM_FIXED + N_SLOTS == NUM_ACTIONS
