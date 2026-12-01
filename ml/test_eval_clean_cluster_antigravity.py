"""Tests for clean cluster-isolated cross-validation audit and tuning.

Verifies:
1. Complete isolation of duplicate clusters in clean CV folds.
2. Valid shapes, probabilities, and accuracy metrics in clean OOF cache.
3. Integrity and consistency of output report, CSV, and JSON deliverables.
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

from eval_clean_cluster_antigravity import (
    CLEAN_CLUSTER_FOLDS,
    TRAIN_DUPLICATE_CLUSTERS,
    audit_fold_leakage,
    calc_macro_recall,
    calculate_ece,
    safe_div,
)

AUDIT_DIR = ROOT / "output/accuracy-tuning-20261102-antigravity/clean-cluster-audit"


def test_clean_cluster_folds_leakage_free():
    """Verify that clean folds strictly eliminate intra-cluster cross-validation leakage."""
    leakage = audit_fold_leakage(CLEAN_CLUSTER_FOLDS, TRAIN_DUPLICATE_CLUSTERS)
    assert len(leakage) == 2

    # Cluster A check
    clust_a = next(item for item in leakage if item["cluster"] == "Cluster_A")
    assert not clust_a["is_leaked"]
    assert len(clust_a["folds_spanning"]) == 1
    assert clust_a["folds_spanning"][0] == 1  # Strictly confined to fold 1

    # Cluster B check
    clust_b = next(item for item in leakage if item["cluster"] == "Cluster_B")
    assert not clust_b["is_leaked"]
    assert len(clust_b["folds_spanning"]) == 1
    assert clust_b["folds_spanning"][0] == 2  # Strictly confined to fold 2

    # Verify all 18 sources are disjointly partitioned
    all_sources = []
    for f in CLEAN_CLUSTER_FOLDS:
        all_sources.extend(f)
    assert len(all_sources) == 18
    assert len(set(all_sources)) == 18


def test_clean_oof_cache_integrity():
    """Verify clean OOF predictions cache exists and contains valid probabilities and labels."""
    cache_file = AUDIT_DIR / "clean_train_oof_predictions.npz"
    assert cache_file.is_file(), f"Missing clean OOF cache at {cache_file}"

    data = np.load(cache_file, allow_pickle=True)
    probs = data["probs"]
    labels = data["labels"]
    times = data["times"]
    sources = data["sources"]

    assert probs.shape == (4329, 6)
    assert labels.shape == (4329,)
    assert times.shape == (4329,)
    assert len(sources) == 4329

    # Probabilities should sum to 1.0 per sample
    row_sums = probs.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    # Check accuracy and macro recall are calculated properly
    preds = probs.argmax(axis=1)
    acc = float((preds == labels).mean())
    macro = calc_macro_recall(labels, preds)

    assert 0.40 <= acc <= 0.50, f"Expected clean OOF accuracy ~44%, got {acc}"
    assert 0.38 <= macro <= 0.50, f"Expected clean OOF macro recall ~42%, got {macro}"


def test_clean_audit_deliverables():
    """Verify that CSV, JSON, and Markdown reports exist with required metrics."""
    csv_file = AUDIT_DIR / "clean_cluster_comparison.csv"
    json_file = AUDIT_DIR / "clean_tuning_results.json"
    report_file = AUDIT_DIR / "clean_cluster_report.md"

    assert csv_file.is_file(), f"Missing {csv_file}"
    assert json_file.is_file(), f"Missing {json_file}"
    assert report_file.is_file(), f"Missing {report_file}"

    # Verify CSV content
    with csv_file.open("r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) >= 14  # 7 variants x 2 scopes

    clean_4_rows = [r for r in reader if "Conservative Clean" in r["scope"]]
    assert len(clean_4_rows) == 7

    # Find raw candidate and baseline rows
    cand_raw = next(r for r in clean_4_rows if "Candidate Default" in r["strategy"])
    base_raw = next(r for r in clean_4_rows if "Baseline Installed" in r["strategy"] and not eval(r["has_rejection"]))

    assert cand_raw["total_windows"] == "3930"
    assert cand_raw["all_window_top1_acc"] == "0.4552"
    assert base_raw["total_windows"] == "3930"
    assert base_raw["all_window_top1_acc"] == "0.2466"

    # Verify JSON content
    data = json.loads(json_file.read_text(encoding="utf-8"))
    assert "clean_cluster_folds" in data
    assert "clean_oof_summary" in data
    assert "clean_tuning" in data
    assert "clean_4_evaluation" in data

    # Verify Markdown report content
    text = report_file.read_text(encoding="utf-8")
    assert "Does the claimed improvement over baseline hold after removing duplicate content?" in text
    assert "YES, EMPHATICALLY YES" in text
    assert "+20.87 percentage points" in text
    assert "45.52%" in text
    assert "24.66%" in text
