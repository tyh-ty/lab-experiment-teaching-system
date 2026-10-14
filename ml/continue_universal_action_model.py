"""Train an exported action package without crossing experiment boundaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_INITIAL_STATE = Path(
    "output/action-model/model1-v3-round9-qy-w20-s20260817/action-baseline.pt"
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--run-name", default="universal-action-continue")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--dataset-weight", type=float, default=2.0)
    parser.add_argument("--initial-state", type=Path, default=DEFAULT_INITIAL_STATE)
    parser.add_argument("--keep-backbone-trainable", action="store_true")
    parser.add_argument(
        "--experiment-id",
        help="Create a model scoped to one experiment instead of updating the global model.",
    )
    parser.add_argument(
        "--experiment-name",
        help="Human-readable name recorded in an experiment-scoped model config.",
    )
    parser.add_argument(
        "--action-model-id",
        help="Safe public directory id for an experiment-scoped model.",
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help="经过独立测试和质量门禁后，才替换正式 action.onnx。",
    )
    return parser.parse_args()


def resolve_path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def safe_model_id(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip())
    normalized = re.sub(r"-+", "-", normalized).strip("-")
    if not normalized:
        raise ValueError("experiment action model id cannot be empty")
    return normalized[:80]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    package = resolve_path(root, args.package)
    initial_state = resolve_path(root, args.initial_state)
    preparation_python = root / ".venv-mediapipe" / "Scripts" / "python.exe"
    training_python = root / ".conda-yolo" / "python.exe"
    if not preparation_python.is_file():
        preparation_python = Path(sys.executable)
    if not training_python.is_file():
        training_python = Path(sys.executable)
    if not initial_state.is_file():
        raise FileNotFoundError(f"现有模型训练状态不存在：{initial_state}")

    prepared_root = root / "ml" / "output" / "universal-action-datasets" / args.run_name
    prepare_command = [
        str(preparation_python),
        str(root / "ml" / "prepare_universal_action_training.py"),
        "--root",
        str(root),
        "--package",
        str(package),
        "--output-dir",
        str(prepared_root),
    ]
    subprocess.run(prepare_command, cwd=root, check=True)
    prepared = json.loads((prepared_root / "prepared.json").read_text(encoding="utf-8"))
    prepared_experiment = prepared.get("experiment")
    if not isinstance(prepared_experiment, dict):
        raise ValueError("prepared training data is missing experiment metadata")
    scoped_training = bool(args.experiment_id)
    experiment_id = str(args.experiment_id or prepared_experiment.get("id") or "")
    experiment_name = str(
        args.experiment_name or prepared_experiment.get("name") or "自定义实验"
    )
    action_model_id = (
        safe_model_id(args.action_model_id or experiment_id)
        if scoped_training
        else None
    )

    train_command = [
        str(training_python),
        str(root / "ml" / "train_pendulum_action_model.py"),
        "--root",
        str(root),
        "--benchmark",
        str(root / "ml" / "benchmarks" / "simple-pendulum-v1.json"),
        "--run-name",
        args.run_name,
        "--feature-schema",
        "pendulum-person-pose-hand-hybrid-v3",
        "--label-mode",
        "universal",
        "--device",
        "auto",
        "--normalization",
        "initial",
        "--reset-classifier",
        "--epochs",
        str(args.epochs),
        "--batch-size",
        "64",
        "--learning-rate",
        str(args.learning_rate),
        "--sequence-length",
        "24" if scoped_training else "12",
        "--seed",
        "20260826",
        "--hard-class-factor",
        "2.0",
        "--ood-loss-weight",
        "0.02",
        "--ood-dataset-dir",
        str(root / "datasets" / "simple-pendulum" / "BV1RbLxzpEBr-ood-train"),
        "--architecture",
        "motion",
        "--selection-metric",
        "macro_recall",
        "--initial-state",
        str(initial_state),
    ]
    if scoped_training:
        train_command.extend(
            [
                "--no-built-in-datasets",
                "--experiment-id",
                experiment_id,
                "--experiment-name",
                experiment_name,
                "--model-name",
                f"{action_model_id}-action-v1",
                "--ood-loss-weight",
                "0",
            ]
        )
    if not args.keep_backbone_trainable:
        train_command.append("--freeze-backbone")
    for item in prepared["datasets"]:
        name = str(item["id"])
        train_command.extend(
            ["--extra-dataset", name, str(Path(item["directory"]).resolve())]
        )
        train_command.extend(["--dataset-weight", name, str(args.dataset_weight)])
    subprocess.run(train_command, cwd=root, check=True)

    run_dir = root / "output" / "action-model" / args.run_name
    candidate = run_dir / "candidate.onnx"
    report_path = run_dir / "training-report.json"
    if not candidate.is_file():
        raise FileNotFoundError(f"训练没有生成候选模型：{candidate}")
    formal_root = root / "projects" / "public" / "models" / "action"
    if scoped_training:
        if action_model_id is None:
            raise RuntimeError("experiment-scoped training is missing action model id")
        deployed_dir = formal_root / "experiments" / action_model_id
        deployed_model = deployed_dir / "action.onnx"
        deployed_config = deployed_dir / "action-config.json"
        backup_dir = deployed_dir / "backups" / args.run_name
        deployment = {
            "status": "deferred-candidate-only",
            "scope": "experiment",
            "actionModelId": action_model_id,
            "targetModelDirectory": str(deployed_dir),
            "reason": "默认只生成本实验候选；通过专项质量门禁后再部署，不影响其他实验。",
        }
        if args.deploy:
            deployed_dir.mkdir(parents=True, exist_ok=True)
            if deployed_model.is_file() or deployed_config.is_file():
                backup_dir.mkdir(parents=True, exist_ok=True)
                if deployed_model.is_file():
                    shutil.copy2(deployed_model, backup_dir / "action.onnx")
                if deployed_config.is_file():
                    shutil.copy2(deployed_config, backup_dir / "action-config.json")
            shutil.copy2(candidate, deployed_model)
            source_config = run_dir / "action-config.json"
            config = json.loads(source_config.read_text(encoding="utf-8"))
            previous_config = (
                json.loads(deployed_config.read_text(encoding="utf-8"))
                if deployed_config.is_file()
                else {}
            )
            config["model"] = "action.onnx"
            config["version"] = int(previous_config.get("version", 0)) + 1
            config["status"] = "experiment-specialized-deployed"
            config["scope"] = f"experiment:{experiment_id}"
            config["experimentId"] = experiment_id
            config["experimentName"] = experiment_name
            config["actionModelId"] = action_model_id
            config["trainingRun"] = args.run_name
            config["modelSha256"] = sha256(deployed_model)
            config["trainingReport"] = str(report_path)
            config["deployedAt"] = datetime.now(timezone.utc).isoformat()
            deployed_config.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            shutil.copy2(report_path, deployed_dir / "training-report.json")
            deployment = {
                "status": "deployed",
                "scope": "experiment",
                "actionModelId": action_model_id,
                "targetModelDirectory": str(deployed_dir),
                "formalModelSha256": sha256(deployed_model),
                "backup": str(backup_dir) if backup_dir.exists() else None,
            }
    else:
        deployed_dir = formal_root
        deployed_model = deployed_dir / "action.onnx"
        deployed_config = deployed_dir / "action-config.json"
        backup_dir = deployed_dir / "backups" / args.run_name
        deployment = {
            "status": "deferred-candidate-only",
            "scope": "global",
            "formalModel": str(deployed_model),
            "formalModelSha256": sha256(deployed_model),
            "reason": "默认不覆盖正式模型；先完成独立测试和质量门禁。",
        }
        if args.deploy:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(deployed_model, backup_dir / "action.onnx")
            shutil.copy2(deployed_config, backup_dir / "action-config.json")
            shutil.copy2(candidate, deployed_model)
            config = json.loads(deployed_config.read_text(encoding="utf-8"))
            config["model"] = "action.onnx"
            config["version"] = int(config.get("version", 1)) + 1
            config["status"] = "continued-training-candidate"
            config["trainingRun"] = args.run_name
            config["continuedFromSha256"] = sha256(backup_dir / "action.onnx")
            config["modelSha256"] = sha256(deployed_model)
            config["trainingReport"] = str(report_path)
            deployed_config.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            deployment = {
                "status": "deployed",
                "scope": "global",
                "formalModel": str(deployed_model),
                "formalModelSha256": sha256(deployed_model),
                "backup": str(backup_dir),
            }

    summary = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "runName": args.run_name,
        "scope": "experiment" if scoped_training else "global",
        "experimentId": experiment_id if scoped_training else None,
        "experimentName": experiment_name if scoped_training else None,
        "actionModelId": action_model_id,
        "package": str(package),
        "initialState": str(initial_state),
        "datasets": prepared["datasets"],
        "candidateModel": str(candidate),
        "deployment": deployment,
        "trainingReport": str(report_path),
        "targetModelDirectory": str(deployed_dir),
        "policy": (
            "experiment-scoped action model; deployment requires explicit --deploy after the scoped quality gate; "
            "the global model and other experiments are unchanged"
            if scoped_training
            else "continued training of one global universal model; deployment requires explicit --deploy after independent validation"
        ),
    }
    (run_dir / "continue-training-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
