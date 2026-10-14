"""Compare a model-2 candidate with the deployed frozen baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=Path(
            "output/action-benchmark/simple-pendulum-v1/model2/boundary-report.json"
        ),
    )
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def resolve_path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def metric(report: dict[str, Any], section: str, name: str) -> float:
    value = report["aggregate"][section][name]
    if not isinstance(value, int | float):
        raise ValueError(f"Missing numeric metric aggregate.{section}.{name}")
    return float(value)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    baseline_path = resolve_path(root, args.baseline_report)
    candidate_path = resolve_path(root, args.candidate_report)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if baseline["benchmark"]["id"] != candidate["benchmark"]["id"]:
        raise RuntimeError("Baseline and candidate use different benchmarks")
    if baseline["benchmark"]["sha256"] != candidate["benchmark"]["sha256"]:
        raise RuntimeError("Baseline and candidate manifest hashes differ")

    model1_accuracy = metric(
        candidate, "model1_on_model2_common_frames", "accuracy"
    )
    model1_accepted_accuracy = metric(
        candidate, "model1_on_model2_common_frames", "accepted_accuracy"
    )
    candidate_accuracy = metric(candidate, "model2_on_common_frames", "accuracy")
    candidate_accepted_accuracy = metric(
        candidate, "model2_on_common_frames", "accepted_accuracy"
    )
    candidate_coverage = metric(candidate, "model2_on_common_frames", "coverage")
    baseline_tracker_accuracy = metric(
        baseline, "tracker_on_common_frames", "accuracy_with_uncovered_as_incorrect"
    )
    candidate_tracker_accuracy = metric(
        candidate, "tracker_on_common_frames", "accuracy_with_uncovered_as_incorrect"
    )
    baseline_segment_f1 = metric(baseline, "annotated_segments", "f1")
    candidate_segment_f1 = metric(candidate, "annotated_segments", "f1")
    candidate_boundary_f1 = metric(candidate, "annotated_boundaries", "f1")

    checks = [
        {
            "name": "model2_accuracy_not_below_model1",
            "passed": candidate_accuracy >= model1_accuracy,
            "actual": candidate_accuracy,
            "required": model1_accuracy,
        },
        {
            "name": "accepted_accuracy_not_below_model1",
            "passed": candidate_accepted_accuracy >= model1_accepted_accuracy,
            "actual": candidate_accepted_accuracy,
            "required": model1_accepted_accuracy,
        },
        {
            "name": "accepted_coverage_at_least_10_percent",
            "passed": candidate_coverage >= 0.1,
            "actual": candidate_coverage,
            "required": 0.1,
        },
        {
            "name": "tracker_accuracy_not_below_deployed",
            "passed": candidate_tracker_accuracy >= baseline_tracker_accuracy,
            "actual": candidate_tracker_accuracy,
            "required": baseline_tracker_accuracy,
        },
        {
            "name": "annotated_boundary_f1_at_least_10_percent",
            "passed": candidate_boundary_f1 >= 0.1,
            "actual": candidate_boundary_f1,
            "required": 0.1,
        },
        {
            "name": "annotated_segment_f1_not_below_deployed",
            "passed": candidate_segment_f1 >= baseline_segment_f1,
            "actual": candidate_segment_f1,
            "required": baseline_segment_f1,
        },
    ]
    passed = all(check["passed"] for check in checks)
    output_path = (
        resolve_path(root, args.output)
        if args.output
        else candidate_path.with_name("quality-gate.json")
    )
    report = {
        "status": "passed" if passed else "rejected",
        "benchmark": candidate["benchmark"],
        "baseline_report": str(baseline_path),
        "candidate_report": str(candidate_path),
        "checks": checks,
        "deployment_allowed": passed,
    }
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
