from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from laboratory_monitoring.constants import BLENDSHAPE_NAMES, EMOTION_CLASSES
from train_emotion_classifier import metrics, softmax


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Evaluate an emotion model on labelled features.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace / "ml" / "artifacts" / "lab-monitor" / "emotion" / "independent-evaluation.json",
    )
    parser.add_argument("--split", choices=("train", "val", "all"), default="val")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if model.get("modelType") not in {
        "standardized-softmax-regression",
        "standardized-mlp-classifier",
    }:
        raise ValueError("unsupported emotion model type")
    if model.get("featureNames") != list(BLENDSHAPE_NAMES):
        raise ValueError("model feature list does not match this runtime")
    classes = [item["kind"] for item in model["classes"]]
    if classes != list(EMOTION_CLASSES):
        raise ValueError("model classes do not match this runtime")

    vectors: list[list[float]] = []
    labels: list[int] = []
    with args.features.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if args.split != "all" and row.get("split") != args.split:
                continue
            label = row.get("label", "")
            if label not in EMOTION_CLASSES:
                raise ValueError(f"invalid label: {label}")
            vectors.append([float(row[name]) for name in BLENDSHAPE_NAMES])
            labels.append(EMOTION_CLASSES.index(label))
    if not vectors:
        raise ValueError("no evaluation rows selected")

    x = np.asarray(vectors, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    mean = np.asarray(model["normalization"]["mean"], dtype=np.float64)
    scale = np.asarray(model["normalization"]["scale"], dtype=np.float64)
    activations = (x - mean) / scale
    classifier = model["classifier"]
    if model["modelType"] == "standardized-softmax-regression":
        layers = [
            {
                "weights": classifier["weights"],
                "bias": classifier["bias"],
                "activation": "linear",
            }
        ]
    else:
        layers = classifier["layers"]
    for layer in layers:
        weights = np.asarray(layer["weights"], dtype=np.float64)
        bias = np.asarray(layer["bias"], dtype=np.float64)
        activations = activations @ weights.T + bias
        if layer["activation"] == "relu":
            activations = np.maximum(0, activations)
        elif layer["activation"] != "linear":
            raise ValueError(f"unsupported activation: {layer['activation']}")
    probabilities = softmax(activations)
    confidence = np.max(probabilities, axis=1)
    minimum_confidence = float(model.get("minimumConfidence", 0.0))
    accepted = confidence >= minimum_confidence
    result = {
        "model": str(args.model.resolve()),
        "features": str(args.features.resolve()),
        "split": args.split,
        "samples": len(y),
        "metrics": metrics(y, np.argmax(probabilities, axis=1)),
        "meanConfidence": float(np.mean(confidence)),
        "confidencePolicy": {
            "minimumConfidence": minimum_confidence,
            "acceptedSamples": int(accepted.sum()),
            "coverage": float(np.mean(accepted)),
            "acceptedAccuracy": (
                float(np.mean(np.argmax(probabilities[accepted], axis=1) == y[accepted]))
                if np.any(accepted)
                else 0.0
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
