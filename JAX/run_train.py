"""
Training starter

    python JAX/run_train.py            # GPU (WSL), default config
    python JAX/run_train.py --iterations 50 --batch 512

"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# GPU startup tuning (see run_demo.py); must precede JAX init.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / ".jaxcache"))

from ellibir_jax.train.config import Config 
from ellibir_jax.train.train import train      


def _parse(cfg: Config) -> Config:
    ap = argparse.ArgumentParser()
    for k, v in cfg.to_dict().items():
        if isinstance(v, tuple):
            ap.add_argument(f"--{k}", nargs="+", type=int, default=None)
        elif isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=None)
    ap.add_argument("--resume", type=str, default=None)
    args = ap.parse_args()
    over = {k: v for k, v in vars(args).items() if k != "resume" and v is not None}
    for k, v in over.items():
        setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) else v)
    return cfg, args.resume


if __name__ == "__main__":
    cfg, resume = _parse(Config())
    train(cfg, resume=resume)
