"""Diagnose the deployed ViT: normalization variants + 8x7 confusion on FER2013."""

from __future__ import annotations

import csv
import io
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WORKSPACE = Path(__file__).resolve().parent.parent
ARCHIVE = WORKSPACE / "ml" / "cache" / "fer2013-cc0.zip"
MODEL = WORKSPACE / "backend" / "emotion_danger" / "emotion" / "vit-emotion-int8.onnx"

BACKEND_ORDER = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt"]
FER2013_ID = {0: "angry", 1: "disgust", 2: "fear", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"}
TRUTH_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

NORMS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "zero-one": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def main() -> None:
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    rows = []
    with zipfile.ZipFile(ARCHIVE) as package:
        with io.TextIOWrapper(package.open("fer2013.csv"), encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["Usage"].strip() != "PublicTest":
                    continue
                rows.append((FER2013_ID[int(row["emotion"])], row["pixels"]))
    print(f"PublicTest rows: {len(rows)}")

    imgs = []
    truths = []
    for name, pixels in rows:
        arr = np.array([int(p) for p in pixels.split()], dtype=np.uint8).reshape(48, 48)
        imgs.append(np.stack([arr] * 3, axis=-1))
        truths.append(name)

    for norm_name, (mean, std) in NORMS.items():
        preds = []
        batch = []
        for rgb in imgs:
            x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
            batch.append(x.transpose(2, 0, 1))
        # batch in chunks of 64
        logits_all = []
        for i in range(0, len(batch), 64):
            chunk = np.stack(batch[i : i + 64])
            logits_all.append(sess.run(None, {input_name: chunk})[0])
        logits = np.concatenate(logits_all)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        argmax = logits.argmax(axis=1)
        acc = float(np.mean([BACKEND_ORDER[a] == t for a, t in zip(argmax, truths)]))
        print(f"\n== norm={norm_name}: backend-order acc={acc:.4f}")
        conf = Counter((t, BACKEND_ORDER[a]) for a, t in zip(argmax, truths))
        print("confusion truth\\pred  " + " ".join(f"{n[:6]:>7}" for n in BACKEND_ORDER))
        for t in TRUTH_NAMES:
            line = f"{t:>20} " + " ".join(
                f"{conf.get((t, p), 0):>7}" for p in BACKEND_ORDER
            )
            print(line)
        # best permutation accuracy via greedy row assignment
        total = len(truths)
        support = {t: sum(1 for x in truths if x == t) for t in TRUTH_NAMES}
        # map each backend index to the truth name it most often fires on
        assign = {}
        for idx, pname in enumerate(BACKEND_ORDER):
            counts = {t: conf.get((t, pname), 0) for t in TRUTH_NAMES}
            assign[pname] = max(counts, key=counts.get)
        remapped = [assign[BACKEND_ORDER[a]] for a in argmax]
        acc2 = float(np.mean([r == t for r, t in zip(remapped, truths)]))
        print(f"greedy-remapped acc={acc2:.4f}  assign={assign}  support={support}")


if __name__ == "__main__":
    main()
