"""Run the frozen model-1 and model-2 baselines and combine their results."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from action_benchmark_manifest import load_benchmark_manifest, resolve_path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=Path("ml/benchmarks/simple-pendulum-v1.json"),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--rebuild-object-cache", action="store_true")
    parser.add_argument("--allow-hash-mismatch", action="store_true")
    return parser.parse_args()


def run_evaluator(script: Path, arguments: list[str], root: Path) -> None:
    command = [sys.executable, str(script), *arguments]
    print(f"running {script.name}", flush=True)
    subprocess.run(command, cwd=root, check=True)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    manifest = load_benchmark_manifest(
        args.benchmark,
        root,
        allow_hash_mismatch=args.allow_hash_mismatch,
    )
    output_dir = (
        resolve_path(root, args.output_dir)
        if args.output_dir
        else root / "output" / "action-benchmark" / manifest.benchmark_id
    )
    model1_output_dir = output_dir / "model1"
    model2_output_dir = output_dir / "model2"
    common_arguments = [
        "--root",
        str(root),
        "--benchmark",
        str(manifest.path),
    ]
    if args.rebuild_object_cache:
        common_arguments.append("--rebuild-object-cache")
    if args.allow_hash_mismatch:
        common_arguments.append("--allow-hash-mismatch")

    run_evaluator(
        root / "ml" / "evaluate_action_independent_datasets.py",
        [*common_arguments, "--output-dir", str(model1_output_dir)],
        root,
    )
    run_evaluator(
        root / "ml" / "evaluate_action_boundary_smoothing.py",
        [*common_arguments, "--output-dir", str(model2_output_dir)],
        root,
    )

    model1_report_path = model1_output_dir / "independent-report.json"
    model2_report_path = model2_output_dir / "boundary-report.json"
    model1_report = json.loads(model1_report_path.read_text(encoding="utf-8"))
    model2_report = json.loads(model2_report_path.read_text(encoding="utf-8"))
    model1 = model1_report["models"][0]
    model2_aggregate = model2_report["aggregate"]
    report = {
        "status": "frozen-action-model-baseline",
        "benchmark": {
            "id": manifest.benchmark_id,
            "path": str(manifest.path),
            "sha256": manifest.sha256,
            "frozen_at": manifest.frozen_at,
        },
        "model1": {
            "sha256": model1["sha256"],
            "independent_datasets": len(model1_report["dataset_manifest"]),
            "metrics": model1["overall"],
            "report": str(model1_report_path),
        },
        "model2": {
            "sha256": model2_report["models"]["model2"]["sha256"],
            "compatible_model1_sha256": model2_report["models"]["model1"][
                "sha256"
            ],
            "independent_datasets": len(model2_report["datasets"]),
            "excluded_seen_training_datasets": model2_report[
                "excluded_seen_training_datasets"
            ],
            "model1_on_common_frames": model2_aggregate[
                "model1_on_model2_common_frames"
            ],
            "model2_on_common_frames": model2_aggregate[
                "model2_on_common_frames"
            ],
            "tracker_on_common_frames": model2_aggregate[
                "tracker_on_common_frames"
            ],
            "annotated_boundaries": model2_aggregate["annotated_boundaries"],
            "annotated_segments": model2_aggregate["annotated_segments"],
            "report": str(model2_report_path),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "baseline-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "benchmark": manifest.benchmark_id,
        "model1": model1["overall"],
        "model2": model2_aggregate["model2_on_common_frames"],
        "tracker": model2_aggregate["tracker_on_common_frames"],
        "report": str(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
