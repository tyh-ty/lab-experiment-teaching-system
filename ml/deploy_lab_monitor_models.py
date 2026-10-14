from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Deploy trained laboratory monitoring models to the web app.")
    parser.add_argument("--component", choices=("all", "emotion", "safety", "posture", "behavior"), default="all")
    parser.add_argument("--emotion-source", type=Path, default=workspace / "ml" / "artifacts" / "lab-monitor" / "emotion-fer2013-mlp-h64")
    parser.add_argument("--safety-source", type=Path, default=workspace / "ml" / "artifacts" / "lab-monitor" / "safety-ppe-v3-640")
    parser.add_argument("--posture-source", type=Path, default=workspace / "ml" / "artifacts" / "lab-monitor" / "posture")
    parser.add_argument("--behavior-source", type=Path, default=workspace / "ml" / "artifacts" / "lab-monitor" / "safety-behavior")
    parser.add_argument("--public-models", type=Path, default=workspace / "projects" / "public" / "models")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def copy_required(source: Path, destination: Path, names: tuple[str, ...]) -> list[dict[str, object]]:
    missing = [name for name in names if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing training artifacts in {source}: {missing}")
    destination.mkdir(parents=True, exist_ok=True)
    result: list[dict[str, object]] = []
    for name in names:
        target = destination / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(source / name, temporary)
        temporary.replace(target)
        result.append({"path": str(target), "bytes": target.stat().st_size, "sha256": sha256(target)})
    return result


def main() -> None:
    args = parse_args()
    public_models = args.public_models.resolve()
    deployed: dict[str, object] = {}
    manifest_path = public_models / "lab-monitor-deployment.json"
    if args.component != "all" and manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            components = existing.get("components") if isinstance(existing, dict) else None
            if isinstance(components, dict):
                deployed.update(components)
        except (OSError, json.JSONDecodeError):
            pass
    if args.component in {"all", "emotion"}:
        emotion_deployed = copy_required(
            args.emotion_source.resolve(),
            public_models / "lab-emotion",
            ("emotion-model.json", "metrics-summary.json"),
        )
        transformer_model = public_models / "lab-emotion" / "vit-emotion-int8.onnx"
        if transformer_model.is_file():
            emotion_deployed.append(
                {
                    "path": str(transformer_model),
                    "bytes": transformer_model.stat().st_size,
                    "sha256": sha256(transformer_model),
                }
            )
        deployed["emotion"] = emotion_deployed
    if args.component in {"all", "safety"}:
        deployed["safety"] = copy_required(
            args.safety_source.resolve(),
            public_models / "lab-safety-yolo",
            ("detector.onnx", "detector-config.json", "metrics-summary.json"),
        )
    if args.component in {"all", "posture"}:
        deployed["posture"] = copy_required(
            args.posture_source.resolve(),
            public_models / "lab-posture",
            ("posture-model.json", "metrics-summary.json"),
        )
    if args.component in {"all", "behavior"}:
        deployed["behavior"] = copy_required(
            args.behavior_source.resolve(),
            public_models / "lab-behavior",
            ("behavior-model.json", "metrics-summary.json"),
        )
    manifest = {
        "schemaVersion": 1,
        "deployedAt": datetime.now(timezone.utc).isoformat(),
        "components": deployed,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
