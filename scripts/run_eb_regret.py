"""Regret of the empirical Bayes predictor in the Gaussian two-level model.

For each number of groups ``m``, group size ``n`` and context size
``n_new``, the script draws training groups, estimates the common
distribution, and compares the plug-in predictive for a new group with
the oracle predictive that knows the common distribution.

Two estimates of the same regret are written: the mean divergence
``KL(oracle || plug-in)`` and the mean difference of logarithmic losses
under the true law of the new group. They must agree up to Monte Carlo
error, which is checked by the test suite on a small configuration.

Usage: python scripts/run_eb_regret.py [--reps 20000] [--out results]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from hbnp import (
    NormalNormal,
    context_error,
    empirical_bayes_fit,
    gaussian_kl,
    gaussian_log_loss,
    normal_predictive,
)

SEED = 20261213
GROUPS = (2, 5, 10, 20, 50, 100, 200, 500, 1000)
GROUP_SIZES = (1, 5, 20)
CONTEXT_SIZES = (0, 1, 5, 20)
MODEL = NormalNormal(mu=0.0, tau=1.0, sigma=1.0)
MAX_CELLS = 2_000_000


def regret_draws(
    model: NormalNormal,
    m: int,
    n: int,
    n_new: int,
    reps: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Draw ``reps`` independent values of the regret and its parts."""
    kl, loss_gap, truncated = [], [], []
    chunk = max(1, min(reps, MAX_CELLS // (m * n)))
    done = 0
    while done < reps:
        size = min(chunk, reps - done)
        noise = rng.standard_normal((size, m, n))
        theta = model.mu + model.tau * rng.standard_normal((size, m))
        y = theta[:, :, None] + model.sigma * noise
        mu_hat, tau2_hat = empirical_bayes_fit(y, model.sigma)
        new_theta, context = model.sample_groups(size, n_new, rng)
        oracle = normal_predictive(
            model.mu, model.tau**2, model.sigma, context
        )
        plugin = normal_predictive(mu_hat, tau2_hat, model.sigma, context)
        kl.append(
            gaussian_kl(oracle.mean, oracle.var, plugin.mean, plugin.var)
        )
        truth = (new_theta, model.sigma**2)
        loss_gap.append(
            gaussian_log_loss(*truth, plugin.mean, plugin.var)
            - gaussian_log_loss(*truth, oracle.mean, oracle.var)
        )
        truncated.append(tau2_hat == 0.0)
        done += size
    return {
        "kl": np.concatenate(kl),
        "loss_gap": np.concatenate(loss_gap),
        "truncated": np.concatenate(truncated),
    }


def run(reps: int) -> list[dict[str, float]]:
    """Run every configuration with its own independent random stream."""
    tasks = [
        (m, n, n_new)
        for m in GROUPS
        for n in GROUP_SIZES
        for n_new in CONTEXT_SIZES
    ]
    streams = np.random.SeedSequence(SEED).spawn(len(tasks))
    rows = []
    for (m, n, n_new), stream in zip(tasks, streams, strict=True):
        draws = regret_draws(
            MODEL, m, n, n_new, reps, np.random.default_rng(stream)
        )
        rows.append(
            {
                "m": m,
                "n": n,
                "n_new": n_new,
                "reps": reps,
                "regret_kl": draws["kl"].mean(),
                "regret_kl_se": draws["kl"].std(ddof=1) / np.sqrt(reps),
                "regret_loss": draws["loss_gap"].mean(),
                "regret_loss_se": draws["loss_gap"].std(ddof=1)
                / np.sqrt(reps),
                "tau2_zero_rate": draws["truncated"].mean(),
                "context_error": context_error(MODEL.tau, MODEL.sigma, n_new),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reps", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = run(args.reps)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "eb_regret.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{value:.6g}" if isinstance(value, float) else value
                    for key, value in row.items()
                }
            )
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
