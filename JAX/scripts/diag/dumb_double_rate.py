"""How often an agent makes the reactive double: going double after another seat did, in a turn
that ends without taking the discard, opening or going out. Self-play, every seat the agent.

    python JAX/scripts/diag/dumb_double_rate.py A.pkl [B.pkl ...] [--batch 2048]
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax                                                     # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import checkpoint, evaluate              # noqa: E402

argv = sys.argv[1:]
batch = int(argv[argv.index("--batch") + 1]) if "--batch" in argv else 2048
paths = [a for i, a in enumerate(argv) if a.endswith(".pkl")]
env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
style = evaluate.make_style(env, 900, {"dumb_double_pen": 1.0})
run = jax.jit(style, static_argnums=(2,))
for p in paths:
    st = run(checkpoint.load_params(p), jax.random.PRNGKey(11), batch, 1.0)
    ev, route = st["events"], st["route"]
    dd, dumb = float(ev["double_decl"]), float(ev["dumb_double"])
    print(f"{os.path.basename(p):28s} per seat-hand: double declared {dd:.3f}, dumb double {dumb:.3f} "
          f"({dumb / max(dd, 1e-9):.0%} of declarations) | seats double {float(route['double']):.2f}, "
          f"caught closed {float(route['caught_closed']):.2f}")
