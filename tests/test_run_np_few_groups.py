import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_np_few_groups  # noqa: E402


def test_split_holds_out_a_fifth_and_at_least_two_groups():
    training, held_out = run_np_few_groups.split(np.zeros((100, 10)))
    assert (training.shape[0], held_out.shape[0]) == (80, 20)
    training, held_out = run_np_few_groups.split(np.zeros((6, 10)))
    assert (training.shape[0], held_out.shape[0]) == (4, 2)


def test_one_run_compares_three_predictors(monkeypatch):
    monkeypatch.setattr(run_np_few_groups, "EVAL_GROUPS", 300)
    rows = run_np_few_groups.one_run((20, 0, 40))
    assert [row["n_new"] for row in rows] == list(run_np_few_groups.EVAL_SIZES)
    for row in rows:
        assert row["regret_eb"] >= 0
        assert row["regret_np_stopped"] >= 0
        assert row["regret_np_last"] >= 0
        assert 1 <= row["best_step"] <= 40
    assert rows == run_np_few_groups.one_run((20, 0, 40))
