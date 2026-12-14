import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_np_context_size  # noqa: E402


def test_one_run_reports_every_evaluation_size(monkeypatch):
    monkeypatch.setattr(run_np_context_size, "EVAL_GROUPS", 500)
    rows = run_np_context_size.one_run(("mean", "1-20", 0, 20))
    assert [row["n_new"] for row in rows] == list(
        run_np_context_size.EVAL_SIZES
    )
    assert all(row["regret"] >= 0 for row in rows)
    assert all(row["var_oracle"] > 1 for row in rows)
    assert {row["aggregation"] for row in rows} == {"mean"}


def test_one_run_is_reproducible(monkeypatch):
    monkeypatch.setattr(run_np_context_size, "EVAL_GROUPS", 200)
    task = ("sum", "5", 1, 15)
    first = run_np_context_size.one_run(task)
    second = run_np_context_size.one_run(task)
    assert first == second
