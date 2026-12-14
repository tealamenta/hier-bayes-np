"""Coverage of the predictive-CLT interval on the Gaussian model.

The exact predictive of the Gaussian two-level model is fed a context
one observation at a time. The variance of Fortini et al. (2026) is
computed from the successive predictive means and compared with the
exact posterior variance of the group mean.

Usage: python scripts/check_predictive_clt.py
"""

from __future__ import annotations

import numpy as np

from hbnp import NormalNormal, predictive_clt_variance

SEED = 20261214
MODEL = NormalNormal(mu=0.0, tau=1.0, sigma=1.0)
SIZES = (20, 100, 500)
REPS = 20_000


def coverage(n: int, rng) -> tuple[float, float, float]:
    """Return coverage of the 95 % interval and both variances."""
    theta, y = MODEL.sample_groups(REPS, n, rng)
    steps = np.arange(1, n + 1)
    tau2, sigma2 = MODEL.tau**2, MODEL.sigma**2
    weight = steps * tau2 / (sigma2 + steps * tau2)
    means = weight * np.cumsum(y, axis=1) / steps + (1 - weight) * MODEL.mu
    start = np.full((REPS, 1), MODEL.mu)
    means = np.concatenate([start, means], axis=1)
    estimate = predictive_clt_variance(means)
    inside = np.abs(theta - means[:, -1]) < 1.96 * np.sqrt(estimate)
    exact = tau2 * sigma2 / (sigma2 + n * tau2)
    return float(inside.mean()), float(np.median(estimate)), exact


def main() -> None:
    streams = np.random.SeedSequence(SEED).spawn(len(SIZES))
    print("n  coverage  median estimate  exact variance")
    for n, stream in zip(SIZES, streams, strict=True):
        rate, estimate, exact = coverage(n, np.random.default_rng(stream))
        print(f"{n:<4d} {rate:.3f}  {estimate:.5f}  {exact:.5f}")


if __name__ == "__main__":
    main()
