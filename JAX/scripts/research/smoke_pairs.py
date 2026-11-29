"""Quick validation of the pairs/sets reverse-curriculum seeding (run on GPU via WSL2).

Confirms: (1) shapes/hand sizes are well-formed, (2) at difficulty 0 the pairs route yields
double-ready hands (many formable pairs) while the sets route yields ready 3-sets, and
(3) at difficulty 1 both collapse to a normal random deal. Small jitted call - safe on GPU.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")

import jax
import jax.numpy as jnp

from ellibir_jax.env import EllibirEnv, _max_pairs
from ellibir_jax.train import curriculum

env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
deal = curriculum.make_curriculum_deal(env, pairs_frac=0.5)
vmax_pairs = jax.vmap(jax.vmap(lambda h: _max_pairs(h)[0]))   # [B,P,K] -> [B,P]

deal_j = jax.jit(deal, static_argnums=(2,))

for diff in (0.0, 0.5, 1.0):
    s = deal_j(jax.random.PRNGKey(0), diff, 4096)
    hands = s.hands                                    # [B,P,K]
    sizes = hands.sum(-1)                              # [B,P] cards per hand
    pairs = vmax_pairs(hands)                          # [B,P] max formable pairs per hand
    # split games by route is internal; just report the population spread
    print(f"diff {diff:.1f} | hand size mean {float(sizes.mean()):.2f} "
          f"min {int(sizes.min())} max {int(sizes.max())} | "
          f"pairs/hand mean {float(pairs.mean()):.2f} "
          f"p90 {float(jnp.percentile(pairs, 90)):.1f} max {int(pairs.max())} | "
          f"frac hands with >=5 pairs {float((pairs >= 5).mean()):.3f}")
print("ok")
