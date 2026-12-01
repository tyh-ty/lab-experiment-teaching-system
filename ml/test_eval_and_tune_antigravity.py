"""Unit tests for Antigravity error analysis and tuning deliverables."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output/accuracy-tuning-20261102-antigravity"


def test_deliverable_files_exist():
    expected_files = [
        "error_analysis.json",
        "error_analysis.md",
        "train_oof_predictions_cache.npz",
        "tuning_cv_results.json",
        "tuning_results.json",
        "tuning_comparison.csv",
        "REPORT.md",
    ]
    for filename in expected_files:
        path = OUTPUT_DIR / filename
        assert path.is_file(), f"Missing required deliverable: {filename}"


def test_error_analysis_json():
    path = OUTPUT_DIR / "error_analysis.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "full_6_videos" in data
    assert "clean_4_videos" in data

    full = data["full_6_videos"]
    assert full["total_windows"] == 5635
    assert full["baseline_accuracy"] == 0.2751
    assert full["candidate_accuracy"] == 0.5145
    assert full["candidate_total_errors"] == 2736
    assert len(full["top_confusion_pairs"]) >= 5
    assert len(full["typical_examples"]) >= 5


def test_tuning_comparison_csv():
    path = OUTPUT_DIR / "tuning_comparison.csv"
    with path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) >= 10
    scopes = {r["scope"] for r in rows}
    assert "6_videos_full" in scopes
    assert "4_videos_clean" in scopes

    # Verify candidate default accuracy
    cand_6 = next(
        r
        for r in rows
        if r["scope"] == "6_videos_full" and r["method"] == "candidate_default"
    )
    assert float(cand_6["top1_accuracy"]) == 0.5145
    assert float(cand_6["accepted_accuracy"]) == 0.8294
