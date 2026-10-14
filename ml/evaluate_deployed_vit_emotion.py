"""Evaluate the deployed ViT emotion ONNX against the FER2013 held-out splits.

Ground truth uses the same 8->5 mapping as backend/emotion_safety.py.
Reports both routing strategies: argmax over 8 logits then map, and
probability-summed 5-class argmax.
"""

from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WORKSPACE = Path(__file__).resolve().parent.parent
ARCHIVE = WORKSPACE / "ml" / "cache" / "fer2013-cc0.zip"
MODEL = WORKSPACE / "backend" / "emotion_danger" / "emotion" / "vit-emotion-int8.onnx"

FER_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt"]
# backend emotion_safety.py EMOTION_MAP
TO_FIVE = {
    "neutral": "calm",
    "happy": "happy",
    "surprise": "surprised",
    "angry": "tense",
    "fear": "tense",
    "disgust": "uncomfortable",
    "sad": "uncomfortable",
    "contempt": "uncomfortable",
}
FER2013_ID = {0: "angry", 1: "disgust", 2: "fear", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"}
FIVE = ["calm", "happy", "surprised", "tense", "uncomfortable"]


def macro_f1(y_true, y_pred, labels):
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def main() -> None:
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    stats = {}
    with zipfile.ZipFile(ARCHIVE) as package:
        with io.TextIOWrapper(package.open("fer2013.csv"), encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                usage = row["Usage"].strip()
                if usage not in ("PublicTest", "PrivateTest"):
                    continue
                truth8 = FER2013_ID[int(row["emotion"])]
                truth5 = TO_FIVE[truth8]
                pixels = np.array([int(p) for p in row["pixels"].split()], dtype=np.uint8)
                img = pixels.reshape(48, 48)
                rgb = np.stack([img] * 3, axis=-1)
                x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
                x = x.astype(np.float32) / 255.0
                x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                    [0.229, 0.224, 0.225], dtype=np.float32
                )
                logits = sess.run(None, {input_name: x.transpose(2, 0, 1)[None]})[0][0]
                probs = np.exp(logits - np.max(logits))
                probs = probs / probs.sum()

                pred8 = FER_CLASSES[int(np.argmax(probs))]
                route_a = TO_FIVE[pred8]
                five_probs = {lbl: 0.0 for lbl in FIVE}
                for name, p in zip(FER_CLASSES, probs):
                    five_probs[TO_FIVE[name]] += float(p)
                route_b = max(five_probs, key=five_probs.get)

                s = stats.setdefault(usage, {k: Counter() for k in ("a", "b")})
                s["a"][(truth5, route_a)] += 1
                s["b"][(truth5, route_b)] += 1

    report = {}
    for usage, s in stats.items():
        for route, key in (("argmax8-then-map", "a"), ("prob-sum-5class", "b")):
            pairs = list(s[key].items())
            y_true = [t for (t, _), c in pairs for _ in range(c)]
            y_pred = [p for (_, p), c in pairs for _ in range(c)]
            acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
            per = {lbl: round(sum(1 for t, p in zip(y_true, y_pred) if t == lbl == p) /
                              max(1, sum(1 for t in y_true if t == lbl)), 3) for lbl in FIVE}
            report[f"{usage}:{route}"] = {
                "accuracy": round(acc, 4),
                "macroF1": round(macro_f1(y_true, y_pred, FIVE), 4),
                "perClassRecall": per,
                "n": len(y_true),
            }
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
