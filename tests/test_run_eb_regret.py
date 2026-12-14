import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_eb_regret  # noqa: E402


def test_two_regret_estimates_agree():
    draws = run_eb_regret.regret_draws(
        run_eb_regret.MODEL, 20, 5, 3, 200_000, np.random.default_rng(10)
    )
    gap = draws["kl"].mean() - draws["loss_gap"].mean()
    error = np.hypot(
        draws["kl"].std(ddof=1), draws["loss_gap"].std(ddof=1)
    ) / np.sqrt(200_000)
    assert abs(gap) < 4 * error
    assert np.all(draws["kl"] >= 0)


def test_regret_decreases_with_the_number_of_groups():
    means = [
        run_eb_regret.regret_draws(
            run_eb_regret.MODEL, m, 5, 1, 20_000, np.random.default_rng(11)
        )["kl"].mean()
        for m in (5, 50, 500)
    ]
    assert means[0] > means[1] > means[2]


def test_chunking_does_not_change_the_number_of_draws():
    draws = run_eb_regret.regret_draws(
        run_eb_regret.MODEL, 1000, 20, 0, 250, np.random.default_rng(12)
    )
    assert draws["kl"].shape == (250,)
