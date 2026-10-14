"""Summarize model-1 benchmark errors into actionable data slices."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "output/action-benchmark/simple-pendulum-v1/model1/independent-report.json"
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def resolve_path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def safe_ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def bool_value(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    report_path = resolve_path(root, args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    timeline_path = Path(report["timeline_csv"])
    if not timeline_path.is_absolute():
        timeline_path = resolve_path(root, timeline_path)
    output_dir = (
        resolve_path(root, args.output_dir)
        if args.output_dir
        else report_path.parent / "error-audit"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    with timeline_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No timeline rows in {timeline_path}")

    labels = report["labels"]
    by_class: dict[str, dict[str, Any]] = {}
    by_dataset: dict[str, dict[str, Any]] = {}
    pair_counts: Counter[tuple[str, str]] = Counter()
    accepted_pair_counts: Counter[tuple[str, str]] = Counter()
    segment_rows: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        expected = row["expected"]
        predicted = row["predicted"]
        accepted = bool_value(row["accepted"])
        correct = bool_value(row["correct"])
        confidence = float(row["confidence"])
        for container, key in (
            (by_class, expected),
            (by_dataset, row["dataset"]),
        ):
            metrics = container.setdefault(
                key,
                {
                    "windows": 0,
                    "correct": 0,
                    "accepted": 0,
                    "accepted_correct": 0,
                    "high_confidence_errors": 0,
                    "confidence_total": 0.0,
                },
            )
            metrics["windows"] += 1
            metrics["correct"] += int(correct)
            metrics["accepted"] += int(accepted)
            metrics["accepted_correct"] += int(accepted and correct)
            metrics["high_confidence_errors"] += int(accepted and not correct)
            metrics["confidence_total"] += confidence
        if not correct:
            pair_counts[(expected, predicted)] += 1
            if accepted:
                accepted_pair_counts[(expected, predicted)] += 1
        segment_rows[(row["dataset"], row["segment_index"], expected)].append(row)

    def finalize(container: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        output = []
        for name, values in container.items():
            windows = int(values["windows"])
            accepted = int(values["accepted"])
            output.append(
                {
                    "name": name,
                    "windows": windows,
                    "accuracy": safe_ratio(int(values["correct"]), windows),
                    "coverage": safe_ratio(accepted, windows),
                    "accepted_accuracy": safe_ratio(
                        int(values["accepted_correct"]), accepted
                    ),
                    "high_confidence_errors": int(
                        values["high_confidence_errors"]
                    ),
                    "mean_confidence": round(
                        float(values["confidence_total"]) / windows, 4
                    ),
                }
            )
        return output

    class_metrics = finalize(by_class)
    class_metrics.sort(
        key=lambda item: (
            item["high_confidence_errors"],
            item["windows"] * (1 - item["accuracy"]),
        ),
        reverse=True,
    )
    dataset_metrics = finalize(by_dataset)
    dataset_metrics.sort(key=lambda item: item["accuracy"])

    segment_metrics = []
    for (dataset, segment_index, expected), values in segment_rows.items():
        prediction_counts = Counter(row["predicted"] for row in values)
        accepted_errors = sum(
            bool_value(row["accepted"]) and not bool_value(row["correct"])
            for row in values
        )
        correct = sum(bool_value(row["correct"]) for row in values)
        segment_metrics.append(
            {
                "dataset": dataset,
                "segment_index": int(segment_index),
                "expected": expected,
                "step": values[0]["step"],
                "windows": len(values),
                "accuracy": safe_ratio(correct, len(values)),
                "accepted_errors": accepted_errors,
                "dominant_prediction": prediction_counts.most_common(1)[0][0],
                "dominant_prediction_windows": prediction_counts.most_common(1)[0][1],
                "start_timestamp_s": float(values[0]["timestamp_s"]),
                "end_timestamp_s": float(values[-1]["timestamp_s"]),
            }
        )
    segment_metrics.sort(
        key=lambda item: (item["accepted_errors"], 1 - item["accuracy"], item["windows"]),
        reverse=True,
    )

    confusion_pairs = []
    for expected in labels:
        for predicted in labels:
            if expected == predicted:
                continue
            errors = pair_counts[(expected, predicted)]
            if errors:
                confusion_pairs.append(
                    {
                        "expected": expected,
                        "predicted": predicted,
                        "errors": errors,
                        "accepted_errors": accepted_pair_counts[(expected, predicted)],
                    }
                )
    confusion_pairs.sort(
        key=lambda item: (item["accepted_errors"], item["errors"]), reverse=True
    )

    audit = {
        "status": "model-1-frozen-benchmark-error-audit",
        "benchmark": report["benchmark"],
        "model": {
            "name": report["models"][0]["name"],
            "sha256": report["models"][0]["sha256"],
            "overall": report["models"][0]["overall"],
        },
        "class_priority": class_metrics,
        "dataset_priority": dataset_metrics,
        "confusion_priority": confusion_pairs,
        "worst_segments": segment_metrics[:40],
        "recommendations": [
            "Prioritize classes with many accepted errors, not only low raw recall.",
            "Use whole-source validation; same-segment time splits are not a deployment gate.",
            "Add training data from new people and fixed classroom camera angles without using frozen benchmark videos.",
        ],
    }
    audit_path = output_dir / "error-audit.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    segments_path = output_dir / "worst-segments.csv"
    with segments_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(segment_metrics[0]))
        writer.writeheader()
        writer.writerows(segment_metrics)
    print(
        json.dumps(
            {
                "class_priority": class_metrics,
                "top_confusions": confusion_pairs[:10],
                "worst_segments": segment_metrics[:10],
                "report": str(audit_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
