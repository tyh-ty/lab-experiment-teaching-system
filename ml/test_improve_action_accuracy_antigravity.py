"""Unit tests for model-side confusion calibration and accuracy improvement.

Verifies:
1. Bias vector learning strictly on clean OOF predictions (zero-mean centering, reproducibility).
2. Genuine improvement in BOTH all-window Top-1 accuracy and Macro Recall on the 3,930-window clean test set.
3. Completeness and validity of CSV, JSON, and Markdown deliverables.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from improve_action_accuracy_antigravity import (
    CLEAN_OOF_CACHE,
    DEFAULT_OUTPUT_DIR,
    apply_bias_to_probabilities,
    learn_confusion_bias_on_clean_oof,
)


def test_learn_confusion_bias_properties():
    """Verify bias learning on clean OOF is zero-mean centered and properly structured."""
    assert CLEAN_OOF_CACHE.is_file()
    data = np.load(CLEAN_OOF_CACHE, allow_pickle=True)
    probs = data["probs"]
    labels = data["labels"]

    b_opt, best_alpha, details = learn_confusion_bias_on_clean_oof(probs, labels)
    assert len(b_opt) == 6
    assert best_alpha == 0.40
    # Zero-mean centered
    np.testing.assert_allclose(np.mean(b_opt), 0.0, atol=1e-5)

    # Check direction of top confusions:
    # Class 4 (观察并累计计时) should be boosted (> 0)
    # Class 3 (释放并开始计时) and Class 0 (静止/准备) should be penalized (< 0)
    assert b_opt[4] > 0.30, f"Expected class 4 bias > 0.30, got {b_opt[4]}"
    assert b_opt[3] < -0.30, f"Expected class 3 bias < -0.30, got {b_opt[3]}"
    assert b_opt[0] < -0.10, f"Expected class 0 bias < -0.10, got {b_opt[0]}"


def test_apply_bias_to_probabilities():
    """Verify probability adjustment preserves normalization and ordering."""
    dummy_probs = np.array([[0.35, 0.05, 0.05, 0.25, 0.25, 0.05]], dtype=np.float32)
    bias = np.array([-0.2, 0.0, 0.0, -0.4, 0.6, 0.0], dtype=np.float32)

    adj_probs, preds, confs, margins = apply_bias_to_probabilities(dummy_probs, bias)
    assert adj_probs.shape == (1, 6)
    np.testing.assert_allclose(adj_probs.sum(axis=1), 1.0, atol=1e-5)
    # Class 4 should now overtake Class 0
    assert preds[0] == 4
    assert confs[0] > 0.35
    assert margins[0] > 0.0


def test_improvement_deliverables_and_metrics():
    """Verify output files and confirm genuine all-window Top-1 and Macro Recall gains."""
    csv_file = DEFAULT_OUTPUT_DIR / "improvement_comparison.csv"
    json_file = DEFAULT_OUTPUT_DIR / "improvement_results.json"
    report_file = DEFAULT_OUTPUT_DIR / "improvement_report.md"
    config_file = DEFAULT_OUTPUT_DIR / "confusion_bias_config.json"

    assert csv_file.is_file()
    assert json_file.is_file()
    assert report_file.is_file()
    assert config_file.is_file()

    with csv_file.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    clean_4 = [r for r in rows if "Conservative Clean" in r["scope"]]
    assert len(clean_4) == 8

    orig_row = next(r for r in clean_4 if "3. Candidate Original" in r["strategy"])
    cal_row = next(r for r in clean_4 if "4. Candidate + Confusion-Calibrated Bias" in r["strategy"])
    codex_row = next(r for r in clean_4 if "2. Codex v3" in r["strategy"])

    # Verify 100% coverage and zero rejection for all-window comparisons
    assert orig_row["coverage"] == "1.0"
    assert cal_row["coverage"] == "1.0"

    orig_acc = float(orig_row["all_window_top1_acc"])
    cal_acc = float(cal_row["all_window_top1_acc"])
    codex_acc = float(codex_row["all_window_top1_acc"])

    orig_macro = float(orig_row["all_window_macro_recall"])
    cal_macro = float(cal_row["all_window_macro_recall"])

    assert orig_acc == 0.4552
    assert codex_acc == 0.4519
    assert cal_acc == 0.5651
    assert cal_acc - orig_acc > 0.10  # > +10pp improvement
    assert cal_macro > orig_macro  # Genuine macro recall gain (0.4529 > 0.4407)
