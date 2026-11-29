"""Entry point for the JAX 51 engine demo (sets up import paths, then runs).

    python JAX/run_demo.py
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../JAX
ROOT = HERE.parent                              # repo root (for the reference engine)
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# GPU startup: skip XLA autotuning (small kernels), use 85% of GPU memory like training
# (a batched step needs about 13 MB per game), and cache compiled code between runs.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jaxcache"))

from ellibir_jax.rollout import main

if __name__ == "__main__":
    main()
