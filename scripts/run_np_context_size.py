"""Regret of a neural process as a function of the context size.

A conditional neural process is trained on the Gaussian two-level
model with context sizes drawn from 1 to 20, once for each of three
aggregations of the context (mean, sum, mean with the size appended).
A control uses the mean aggregation with a single context size, and
the mean aggregation is also trained four times longer to see how much
of its error is a matter of training time. The regret, the expected
divergence from the exact predictive to the network's, is then
estimated for context sizes inside and outside the training range.

Usage: python scripts/run_np_context_size.py [--steps 20000]
"""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hbnp import NormalNormal, gaussian_kl, normal_predictive
from hbnp.neural import AGGREGATIONS, GaussianNeuralProcess, train

SEED = 20261214
MODEL = NormalNormal(mu=0.0, tau=1.0, sigma=1.0)
TRAIN_SIZES = tuple(range(1, 21))
CONTROL_SIZE = 5
EVAL_SIZES = (1, 2, 3, 5, 10, 20, 40, 100)
SEEDS = (0, 1, 2, 3, 4)
EVAL_GROUPS = 20_000
LONG_FACTOR = 4
LONG_SEEDS = (0, 1, 2)


def evaluate(network: GaussianNeuralProcess, rng) -> list[dict]:
    """Estimate the regret of the network for every evaluation size."""
    rows = []
    for n in EVAL_SIZES:
        _, context = MODEL.sample_groups(EVAL_GROUPS, n, rng)
        oracle = normal_predictive(
            MODEL.mu, MODEL.tau**2, MODEL.sigma, context
        )
        guess = network.predict(context)
        kl = gaussian_kl(oracle.mean, oracle.var, guess.mean, guess.var)
        rows.append(
            {
                "n_new": n,
                "regret": kl.mean(),
                "regret_se": kl.std(ddof=1) / np.sqrt(kl.size),
                "var_network": np.median(guess.var),
                "var_oracle": oracle.var[0],
            }
        )
    return rows


def one_run(task: tuple[str, str, int, int]) -> list[dict]:
    """Train one network and return its evaluation rows."""
    aggregation, regime, seed, steps = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = GaussianNeuralProcess(aggregation)
    sizes = TRAIN_SIZES if regime == "1-20" else (CONTROL_SIZE,)
    history = train(network, MODEL, sizes, steps, seed=SEED + seed)
    label = sorted(AGGREGATIONS).index(aggregation)
    child = np.random.SeedSequence([SEED, seed, label, len(sizes)])
    rows = evaluate(network, np.random.default_rng(child))
    final = float(np.mean(history[-500:]))
    for row in rows:
        row.update(
            aggregation=aggregation,
            train_sizes=regime,
            seed=seed,
            steps=steps,
            final_loss=final,
        )
    return rows


def run(steps: int, workers: int) -> pd.DataFrame:
    """Train every configuration and gather the regret estimates."""
    tasks = [(a, "1-20", s, steps) for a in AGGREGATIONS for s in SEEDS]
    tasks += [("mean", str(CONTROL_SIZE), s, steps) for s in SEEDS]
    longer = LONG_FACTOR * steps
    tasks += [("mean", "1-20", s, longer) for s in LONG_SEEDS]
    with multiprocessing.Pool(workers) as pool:
        chunks = pool.map(one_run, tasks)
    columns = [
        "aggregation",
        "train_sizes",
        "seed",
        "steps",
        "n_new",
        "regret",
        "regret_se",
        "var_network",
        "var_oracle",
        "final_loss",
    ]
    rows = [row for chunk in chunks for row in chunk]
    return pd.DataFrame(rows)[columns]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="results/np_context_size.csv")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    run(args.steps, args.workers).to_csv(out, index=False, float_format="%.8g")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
