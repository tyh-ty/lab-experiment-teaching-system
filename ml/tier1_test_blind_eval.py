"""Unit tests for ml/tier1_blind_eval.py (hash refusal and metrics on toy data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tier1_blind_eval as t1


def test_verify_hashes_refuses_changed_input(tmp_path: Path) -> None:
    target = tmp_path / "model.bin"
    target.write_bytes(b"original")
    recorded = {"model.bin": t1.sha256(target)}
    t1.verify_hashes(recorded, root=tmp_path)
    target.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="changed model.bin"):
        t1.verify_hashes(recorded, root=tmp_path)


def test_verify_hashes_refuses_missing_input(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="missing gone.bin"):
        t1.verify_hashes({"gone.bin": "0" * 64}, root=tmp_path)


def test_window_metrics_excludes_unlabelled_and_computes_recall_precision() -> None:
    y = np.array([0, 0, 1, 1, -1])
    predicted = np.array([0, 1, 1, 1, 0])
    result = t1.window_metrics(y, predicted, [0, 1, 2], ["a", "b", "c"])
    assert result["windows"] == 4 and result["correct"] == 3
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert result["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert result["per_class"]["c"]["recall"] is None
    assert result["macro_recall"] == pytest.approx(0.75)


def test_step_summary_balanced_accuracy_and_gap() -> None:
    rows = [{"steps": [{"truth": True, "detected": True}, {"truth": True, "detected": False},
                       {"truth": False, "detected": True}, {"truth": False, "detected": False}],
             "auto_score": 60, "label_score": 70}]
    s = t1.step_summary(rows)
    assert (s["hit"], s["miss"], s["false"], s["reject"], s["agree"]) == (1, 1, 1, 1, 2)
    assert s["balanced_accuracy"] == pytest.approx(0.5)
    assert s["mean_score_gap"] == pytest.approx(10)


def test_truth_grid_and_ticks() -> None:
    segments = [(1.0, 2.0, 3), (2.0, 2.5, 4)]
    times = np.array([0.5, 1.0, 1.5, 2.0, 2.4, 3.0])
    assert t1.truth_on_grid(times, segments).tolist() == [-1, 3, 3, 4, 4, -1]
    ticks = t1.truth_ticks(segments)
    assert (ticks == 3).sum() == 10 and (ticks == 4).sum() == 5


def test_passes_rule_requires_both_conditions() -> None:
    ref = {"window": {"accuracy": 0.5}, "steps": {"balanced_accuracy": 0.6}}
    assert t1.passes_rule({"window": {"accuracy": 0.6}, "steps": {"balanced_accuracy": 0.6}}, ref)
    assert not t1.passes_rule({"window": {"accuracy": 0.6}, "steps": {"balanced_accuracy": 0.5}}, ref)
    assert not t1.passes_rule({"window": {"accuracy": 0.5}, "steps": {"balanced_accuracy": 0.9}}, ref)
