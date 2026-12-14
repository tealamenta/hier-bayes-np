"""Regret of a neural process trained on a limited number of groups.

A fixed collection of ``m`` groups of 10 observations is drawn from the
Gaussian two-level model. A conditional neural process (mean of the
encodings with the context size appended) is trained on it, a fifth of
the groups being held out for early stopping. Its regret on new groups
is compared with that of the empirical Bayes plug-in fitted on the same
``m`` groups, and with the same network without early stopping.

Usage: python scripts/run_np_few_groups.py [--steps 5000]
"""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hbnp import (
    NormalNormal,
    empirical_bayes_fit,
    gaussian_kl,
    normal_predictive,
)
from hbnp.neural import GaussianNeuralProcess, train_on_groups

SEED = 20261215
MODEL = NormalNormal(mu=0.0, tau=1.0, sigma=1.0)
GROUPS = (10, 30, 100, 300, 1000, 3000)
GROUP_SIZE = 10
EVAL_SIZES = (1, 5, 9)
SEEDS = (0, 1, 2, 3, 4)
EVAL_GROUPS = 20_000


def split(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the training groups and the held-out fifth."""
    held = max(2, groups.shape[0] // 5)
    return groups[held:], groups[:held]


def one_run(task: tuple[int, int, int]) -> list[dict]:
    """Train on one collection of groups and evaluate three predictors."""
    m, seed, steps = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    streams = np.random.SeedSequence([SEED, m, seed]).spawn(2)
    _, groups = MODEL.sample_groups(
        m, GROUP_SIZE, np.random.default_rng(streams[0])
    )
    training, held_out = split(groups)
    network = GaussianNeuralProcess("mean_size")
    report = train_on_groups(
        network, training, steps, seed=SEED + seed, validation=held_out
    )
    last = GaussianNeuralProcess("mean_size")
    last.load_state_dict(report["last_state"])
    mu_hat, tau2_hat = empirical_bayes_fit(groups, MODEL.sigma)
    rng = np.random.default_rng(streams[1])
    rows = []
    for n in EVAL_SIZES:
        _, context = MODEL.sample_groups(EVAL_GROUPS, n, rng)
        oracle = normal_predictive(
            MODEL.mu, MODEL.tau**2, MODEL.sigma, context
        )
        plug = normal_predictive(mu_hat, tau2_hat, MODEL.sigma, context)
        row = {
            "m": m,
            "seed": seed,
            "steps": steps,
            "n_new": n,
            "best_step": report["best_step"],
            "regret_eb": gaussian_kl(
                oracle.mean, oracle.var, plug.mean, plug.var
            ).mean(),
        }
        for name, net in (("stopped", network), ("last", last)):
            guess = net.predict(context)
            row[f"regret_np_{name}"] = gaussian_kl(
                oracle.mean, oracle.var, guess.mean, guess.var
            ).mean()
        rows.append(row)
    return rows


def run(steps: int, workers: int) -> pd.DataFrame:
    """Run every number of groups and seed."""
    tasks = [(m, seed, steps) for m in GROUPS for seed in SEEDS]
    with multiprocessing.Pool(workers) as pool:
        chunks = pool.map(one_run, tasks, chunksize=1)
    return pd.DataFrame([row for chunk in chunks for row in chunk])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=5_000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="results/np_few_groups.csv")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run(args.steps, args.workers).to_csv(out, index=False, float_format="%.8g")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
