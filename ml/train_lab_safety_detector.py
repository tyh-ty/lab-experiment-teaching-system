from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import onnx

from laboratory_monitoring.constants import SAFETY_CLASSES
from laboratory_monitoring.dataset_validation import (
    audit_safety_dataset,
    safety_audit_dict,
)


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    local_weights = workspace / ".conda-yolo" / "weights" / "yolo11n.pt"
    parser = argparse.ArgumentParser(
        description="Train and export the independent laboratory safety YOLO detector."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default=str(local_weights) if local_weights.is_file() else "yolo11n.pt")
    parser.add_argument("--output", type=Path, default=workspace / "ml" / "artifacts" / "lab-monitor" / "safety")
    parser.add_argument("--project", type=Path, default=workspace / "ml" / "runs" / "lab-safety")
    parser.add_argument("--name", default="lab-safety-yolo11n")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def metrics_dict(result: object) -> dict[str, float]:
    raw = getattr(result, "results_dict", None)
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in raw.items()
        if isinstance(value, (int, float))
    }


def detector_config(input_name: str, output_name: str, model_hash: str) -> dict[str, object]:
    geometry = (
        {
            "minAreaRatio": 0.0005,
            "maxAreaRatio": 0.65,
            "minAspectRatio": 0.15,
            "maxAspectRatio": 7.0,
            "maxElongation": 8.0,
        },
        {
            "minAreaRatio": 0.0005,
            "maxAreaRatio": 0.55,
            "minAspectRatio": 0.2,
            "maxAspectRatio": 5.0,
            "maxElongation": 5.0,
        },
    )
    return {
        "version": 1,
        "architecture": "yolo11n-lab-safety",
        "model": f"detector.onnx?v={model_hash[:12]}",
        "input": {
            "name": input_name,
            "size": 640,
            "layout": "NCHW",
            "dtype": "float32",
            "letterbox": True,
            "padValue": 114,
        },
        "output": {
            "name": output_name,
            "layout": "BCN",
            "boxFormat": "cxcywh",
            "coordinates": "pixels",
        },
        "defaultConfidenceThreshold": 0.25,
        "nms": {"iouThreshold": 0.45, "maxDetections": 12},
        "classes": [
            {
                "id": index,
                "prompt": name,
                "minimumConfidence": 0.35 if index == 0 else 0.30,
                "geometry": geometry[index],
            }
            for index, name in enumerate(SAFETY_CLASSES)
        ],
    }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.imgsz <= 0 or args.batch == 0 or args.workers < 0:
        raise ValueError("invalid training arguments")
    data = args.data.resolve()
    audit = audit_safety_dataset(data)
    if args.check_only:
        print(json.dumps({"valid": True, "audit": safety_audit_dict(audit)}, ensure_ascii=False, indent=2))
        return

    from ultralytics import YOLO

    effective_epochs = 1 if args.smoke else args.epochs
    model = YOLO(args.model)
    train_result = model.train(
        data=str(data),
        epochs=effective_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        seed=42,
        deterministic=True,
        amp=False,
        val=True,
        plots=True,
        save=True,
        patience=0 if args.smoke else 30,
        verbose=True,
    )
    trainer = getattr(model, "trainer", None)
    if trainer is None:
        raise RuntimeError("Ultralytics did not expose the trainer")
    best_source = Path(trainer.best).resolve()
    if not best_source.is_file():
        raise FileNotFoundError(f"best checkpoint not found: {best_source}")
    best_model = YOLO(str(best_source))
    val_result = best_model.val(
        data=str(data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(Path(trainer.save_dir) / "posttrain"),
        name="best-validation",
        exist_ok=True,
        seed=42,
        deterministic=True,
        plots=True,
        verbose=True,
    )
    exported = Path(
        best_model.export(
            format="onnx",
            imgsz=640,
            batch=1,
            device=args.device,
            half=False,
            dynamic=False,
            simplify=True,
            opset=17,
            nms=False,
        )
    ).resolve()
    graph = onnx.load(str(exported))
    onnx.checker.check_model(graph)
    input_name = graph.graph.input[0].name
    output_name = graph.graph.output[0].name

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    best_destination = output / "best.pt"
    onnx_destination = output / "detector.onnx"
    shutil.copy2(best_source, best_destination)
    shutil.copy2(exported, onnx_destination)
    model_hash = sha256(onnx_destination)
    config_path = output / "detector-config.json"
    write_json(config_path, detector_config(input_name, output_name, model_hash))
    summary: dict[str, Any] = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "laboratory-safety-object-detection",
        "classes": list(SAFETY_CLASSES),
        "smoke": args.smoke,
        "validationSplitIndependentFromTraining": True,
        "independentLaboratoryEvaluation": False,
        "requestedEpochs": args.epochs,
        "effectiveEpochs": effective_epochs,
        "data": str(data),
        "datasetAudit": safety_audit_dict(audit),
        "trainMetrics": metrics_dict(train_result),
        "validationMetrics": metrics_dict(val_result),
        "artifacts": {
            "bestPt": {"path": best_destination.name, "sha256": sha256(best_destination)},
            "onnx": {"path": onnx_destination.name, "sha256": model_hash},
            "detectorConfig": config_path.name,
        },
        "warning": "Public-dataset validation metrics are not independent laboratory-camera accuracy.",
    }
    metrics_path = output / "metrics-summary.json"
    write_json(metrics_path, summary)
    print(json.dumps({"output": str(output), "validationMetrics": summary["validationMetrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
