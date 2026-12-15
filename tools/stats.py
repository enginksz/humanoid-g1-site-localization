"""Bootstrap confidence intervals for per-seed metrics (ATE, F1, ...).

  python3 tools/stats.py 0.031 0.035 0.029
"""
from __future__ import annotations

import sys

import numpy as np


def bootstrap_ci(values, alpha: float = 0.05, n_boot: int = 10000, seed: int = 0):
    """Percentile bootstrap CI of the mean. Returns (mean, low, high)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("no values")
    mean = float(x.mean())
    if x.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def main():
    vals = [float(v) for v in sys.argv[1:]]
    if not vals:
        sys.exit(__doc__)
    m, lo, hi = bootstrap_ci(vals)
    print(f"n={len(vals)} mean={m:.4f} 95% CI [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
