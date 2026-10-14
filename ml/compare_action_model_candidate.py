"""Apply the frozen deployment gate to a model-1 candidate report.

The gate compares like-for-like reports only. A report produced from custom
training videos, or with a different label vocabulary, cannot be compared to
the frozen pendulum benchmark even when its numeric accuracy looks better.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LEGACY_LABEL_MODE = "legacy"
FROZEN_SELECTION_MODE = "frozen-manifest"
LEGACY_LABELS = [
    "静止/准备",
    "测量摆长",
    "测量摆球直径",
    "释放并开始计时",
    "观察并累计计时",
    "记录数据",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=Path(
            "output/action-benchmark/simple-pendulum-v1/model1/independent-report.json"
        ),
    )
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def resolve_path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def numeric(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Missing numeric value: {label}")
    return float(value)


def report_model(report: dict[str, Any], report_name: str) -> dict[str, Any]:
    models = report.get("models")
    if not isinstance(models, list) or not models or not isinstance(models[0], dict):
        raise ValueError(f"{report_name} does not contain a model report")
    model = models[0]
    if not isinstance(model.get("overall"), dict):
        raise ValueError(f"{report_name} does not contain overall metrics")
    return model


def report_labels(report: dict[str, Any], report_name: str) -> list[str]:
    value = report.get("labels")
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{report_name} labels are missing or invalid")
    return [item.strip() for item in value]


def dataset_ids(report: dict[str, Any], report_name: str) -> list[str]:
    value = report.get("dataset_manifest")
    if not isinstance(value, list) or not value:
        raise ValueError(f"{report_name} dataset_manifest is missing or empty")
    result: list[str] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{report_name} dataset_manifest contains an invalid item")
        dataset_id = item.get("dataset") or item.get("id")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise ValueError(f"{report_name} dataset_manifest contains an item without an id")
        result.append(dataset_id.strip())
    if len(result) != len(set(result)):
        raise ValueError(f"{report_name} dataset_manifest contains duplicate ids")
    return result


def inferred_label_mode(report: dict[str, Any], labels: list[str]) -> str:
    value = report.get("label_mode")
    if isinstance(value, str) and value.strip():
        return value.strip()
    # Reports produced before label_mode was recorded used the frozen legacy
    # vocabulary. Keep that compatibility explicit rather than guessing.
    return LEGACY_LABEL_MODE if labels == LEGACY_LABELS else "unknown"


def check(
    name: str,
    passed: bool,
    actual: Any,
    required: Any,
    reason: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "passed": bool(passed),
        "actual": actual,
        "required": required,
    }
    if reason:
        result["reason"] = reason
    return result


def write_gate(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    baseline_path = resolve_path(root, args.baseline_report)
    candidate_path = resolve_path(root, args.candidate_report)
    output_path = (
        resolve_path(root, args.output)
        if args.output
        else candidate_path.with_name("quality-gate.json")
    )

    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            raise ValueError("Baseline and candidate reports must be JSON objects")

        baseline_labels = report_labels(baseline, "baseline")
        candidate_labels = report_labels(candidate, "candidate")
        baseline_model = report_model(baseline, "baseline")
        candidate_model = report_model(candidate, "candidate")
        baseline_overall = baseline_model["overall"]
        candidate_overall = candidate_model["overall"]
        baseline_dataset_ids = dataset_ids(baseline, "baseline")
        candidate_dataset_ids = dataset_ids(candidate, "candidate")

        baseline_benchmark = baseline.get("benchmark")
        candidate_benchmark = candidate.get("benchmark")
        if not isinstance(baseline_benchmark, dict) or not isinstance(
            candidate_benchmark, dict
        ):
            raise ValueError("Baseline and candidate benchmark metadata are required")

        baseline_mode = inferred_label_mode(baseline, baseline_labels)
        candidate_mode = inferred_label_mode(candidate, candidate_labels)
        baseline_selection = baseline_benchmark.get("selection_mode")
        candidate_selection = candidate_benchmark.get("selection_mode")
        baseline_schema = baseline.get("feature_schema")
        candidate_schema = candidate.get("feature_schema")
        baseline_sequence = baseline.get("sequence_length")
        candidate_sequence = candidate.get("sequence_length")
        candidate_manifest = candidate.get("dataset_manifest")

        checks = [
            check(
                "benchmark_id_matches",
                baseline_benchmark.get("id") == candidate_benchmark.get("id"),
                candidate_benchmark.get("id"),
                baseline_benchmark.get("id"),
            ),
            check(
                "benchmark_hash_matches",
                baseline_benchmark.get("sha256") == candidate_benchmark.get("sha256"),
                candidate_benchmark.get("sha256"),
                baseline_benchmark.get("sha256"),
            ),
            check(
                "candidate_uses_frozen_manifest",
                candidate_selection == FROZEN_SELECTION_MODE,
                candidate_selection,
                FROZEN_SELECTION_MODE,
                "不能用 custom 数据集评估结果与冻结独立基线比较",
            ),
            check(
                "baseline_uses_frozen_manifest",
                baseline_selection in (None, FROZEN_SELECTION_MODE),
                baseline_selection,
                FROZEN_SELECTION_MODE,
            ),
            check(
                "label_mode_matches",
                baseline_mode == candidate_mode,
                candidate_mode,
                baseline_mode,
                "旧基线缺少 label_mode 时按 legacy 兼容",
            ),
            check(
                "labels_match",
                baseline_labels == candidate_labels,
                candidate_labels,
                baseline_labels,
                "标签名称和顺序必须一致，避免混淆通用槽位与单摆语义",
            ),
            check(
                "feature_schema_matches",
                baseline_schema == candidate_schema,
                candidate_schema,
                baseline_schema,
            ),
            check(
                "candidate_sequence_length_valid",
                isinstance(candidate_sequence, int)
                and 2 <= candidate_sequence <= 60,
                candidate_sequence,
                "2-60; the browser reads the candidate model contract from action-config.json",
                "时序长度是模型输入契约的一部分，可以在候选模型中升级；部署时必须同步更新 action-config.json",
            ),
            check(
                "minimum_confidence_matches",
                baseline.get("minimum_confidence") == candidate.get("minimum_confidence"),
                candidate.get("minimum_confidence"),
                baseline.get("minimum_confidence"),
            ),
            check(
                "dataset_ids_match",
                sorted(baseline_dataset_ids) == sorted(candidate_dataset_ids),
                sorted(candidate_dataset_ids),
                sorted(baseline_dataset_ids),
                "候选必须在同一组冻结独立视频上评估",
            ),
            check(
                "candidate_dataset_roles_are_independent",
                isinstance(candidate_manifest, list)
                and all(
                    isinstance(item, dict)
                    and item.get("role") == "independent-test"
                    for item in candidate_manifest
                ),
                [
                    item.get("role") if isinstance(item, dict) else None
                    for item in candidate_manifest or []
                ],
                "independent-test",
            ),
        ]

        candidate_macro_recall = candidate_overall.get(
            "macro_recall_supported_classes", candidate_overall.get("macro_recall")
        )
        metric_checks = [
            check(
                "accuracy_not_below_deployed",
                numeric(candidate_overall.get("accuracy"), "accuracy")
                >= numeric(baseline_overall.get("accuracy"), "baseline accuracy"),
                candidate_overall.get("accuracy"),
                baseline_overall.get("accuracy"),
            ),
            check(
                "macro_recall_at_least_30_percent",
                numeric(candidate_macro_recall, "macro recall") >= 0.3,
                candidate_macro_recall,
                0.3,
            ),
            check(
                "accepted_accuracy_at_least_50_percent",
                numeric(candidate_overall.get("accepted_accuracy"), "accepted accuracy")
                >= 0.5,
                candidate_overall.get("accepted_accuracy"),
                0.5,
            ),
            check(
                "coverage_at_least_20_percent",
                numeric(candidate_overall.get("coverage"), "coverage") >= 0.2,
                candidate_overall.get("coverage"),
                0.2,
            ),
        ]
        checks.extend(metric_checks)
        passed = all(item["passed"] for item in checks)
        candidate_model_path = candidate_model.get("path")
        training_run = (
            Path(candidate_model_path).parent.name
            if isinstance(candidate_model_path, str) and candidate_model_path
            else candidate_path.parent.parent.name
        )
        gate_report = {
            "status": "passed" if passed else "rejected",
            "benchmark": candidate_benchmark,
            "baseline_report": str(baseline_path),
            "candidate_report": str(candidate_path),
            "baseline_metrics": baseline_overall,
            "candidate_metrics": candidate_overall,
            "candidate_model": {
                "training_run": training_run,
                "path": candidate_model.get("path"),
                "sha256": candidate_model.get("sha256"),
            },
            "checks": checks,
            "deployment_allowed": passed,
            "compatibility_note": (
                "A passing model 1 still requires retraining model 2 because model 2 "
                "is hash-bound to the currently deployed model 1."
            ),
        }
    except Exception as error:
        gate_report = {
            "status": "rejected",
            "baseline_report": str(baseline_path),
            "candidate_report": str(candidate_path),
            "checks": [
                check(
                    "report_contract_loadable",
                    False,
                    str(error),
                    "可读取且结构完整的基线/候选报告",
                )
            ],
            "deployment_allowed": False,
            "error": str(error),
        }
        passed = False

    write_gate(output_path, gate_report)
    print(json.dumps(gate_report, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
