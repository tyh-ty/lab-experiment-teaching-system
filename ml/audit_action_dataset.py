"""Freeze a source-separated evaluation split and audit the weakest actions.

Read-only: cached RGB features only, the served model on CPU, no training and no
annotation changes. The held-out set is the one the served model was measured on, so
new candidates can be compared with it on identical videos and windows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import train_universal_semantic_model as semantic
from predict_universal_video import MODEL_DIR, load_members

WEAK_ACTIONS = ("wire_connect", "pull_scale", "heat", "weigh")
# 已有来源审计：这两段与训练视频疑似同一原片；alum-03 与训练的明矾片段同场录制。
SUSPECT_SOURCES = {"BV13HmhBxELP": "near-duplicate of training BV1dHo6BUEQG",
                   "BV16Q7wzTEHB": "near-duplicate of training BV12c411S7Hw"}
DIAGNOSTIC_VIDEOS = {semantic.SAME_SESSION: "same recording session as training alum videos"}
TICKS_PER_SECOND = 10
SEGMENT_BREAK_SECONDS = 1.0


def split_row(video: dict, split: str) -> dict:
    reason = SUSPECT_SOURCES.get(video["source"]) or DIAGNOSTIC_VIDEOS.get(video["id"], "")
    return {"video_id": video["id"], "source": video["source"], "split": split,
            "independent": "no" if reason else "yes", "note": reason,
            "windows": len(video["labels"]), "feature_frames": len(video["rgb"]),
            "frames_dir": str(video.get("frames", "")),
            "labels_sha256": hashlib.sha256(video["labels"].tobytes() + video["times"].tobytes()).hexdigest()}


def label_segments(video: dict, action: int) -> list[tuple[float, float, int]]:
    """Continuous stretches of one action as (start, end, windows)."""
    times = video["times"][video["labels"] == action]
    if not len(times):
        return []
    breaks = np.flatnonzero(np.diff(times) > SEGMENT_BREAK_SECONDS) + 1
    return [(float(part[0]), float(part[-1]), len(part)) for part in np.split(times, breaks)]


def head_predict(members: list, video: dict) -> np.ndarray:
    x = semantic.window_inputs(video, semantic.ARM)
    with torch.inference_mode():
        return np.mean([model(torch.from_numpy((x - mean) / std)).softmax(1).numpy()
                        for model, mean, std in members], axis=0)


def action_rows(train: list[dict], held: list[dict], probabilities: dict[str, np.ndarray], action: str) -> dict:
    index = semantic.ACTIONS.index(action)
    # 训练窗口按 0.5 秒取样，留出窗口按 0.1 秒取样，比较时统一换算成秒。
    train_rows = [{"video": video["id"], "source": video["source"],
                   "segments": len(label_segments(video, index)),
                   "seconds": round(float((video["labels"] == index).sum()) * semantic.TRAIN_STRIDE / TICKS_PER_SECOND, 1)}
                  for video in train if (video["labels"] == index).any()]
    held_rows = []
    for video in held:
        picked = video["labels"] == index
        if not picked.any():
            continue
        predicted = probabilities[video["id"]][picked].argmax(1)
        confusion = Counter(semantic.ACTIONS[c] for c in predicted.tolist())
        held_rows.append({"video": video["id"], "source": video["source"], "segments": label_segments(video, index),
                          "windows": int(picked.sum()), "correct": int((predicted == index).sum()),
                          "recall": round(float((predicted == index).mean()), 4),
                          "true_class_mean_probability": round(float(probabilities[video["id"]][picked, index].mean()), 4),
                          "predicted_as": confusion.most_common(4)})
    return {"action": action, "train_videos": len(train_rows), "train_sources": len({row["source"] for row in train_rows}),
            "train_segments": sum(row["segments"] for row in train_rows),
            "train_seconds": round(sum(row["seconds"] for row in train_rows), 1), "train": train_rows,
            "heldout_videos": len(held_rows), "heldout_windows": sum(row["windows"] for row in held_rows),
            "heldout_correct": sum(row["correct"] for row in held_rows), "heldout": held_rows}


def write_split(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/dataset-audit-20261102-claude")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    annotated_train, annotated_tests = semantic.annotated_videos(None, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(None, device)
    train, held = annotated_train + pendulum_train, annotated_tests + pendulum_tests
    overlap = {v["source"] for v in train} & {v["source"] for v in held}
    if overlap:
        raise ValueError(f"Held-out sources appear in training: {sorted(overlap)}")
    rows = [split_row(video, "train") for video in train] + [split_row(video, "heldout") for video in held]
    write_split(args.output / "split.csv", rows)

    members, actions = load_members(MODEL_DIR, device)
    if actions != semantic.ACTIONS:
        raise ValueError("Served model action order differs from the training vocabulary")
    probabilities = {video["id"]: head_predict(members, video) for video in held}
    report = {
        "model": MODEL_DIR.name,
        "split_counts": Counter(f"{row['split']}-{row['independent']}" for row in rows),
        "source_overlap": sorted(overlap),
        "suspect_train_mates_kept_in_train": sorted(v["id"] for v in train if v["source"] in {"BV1dHo6BUEQG", "BV12c411S7Hw"}),
        "all_action_train_seconds": {
            action: round(sum(float((v["labels"] == i).sum()) for v in train) * semantic.TRAIN_STRIDE / TICKS_PER_SECOND, 1)
            for i, action in enumerate(semantic.ACTIONS)},
        "weak_actions": {action: action_rows(train, held, probabilities, action) for action in WEAK_ACTIONS},
    }
    (args.output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "weak_actions"}, ensure_ascii=False))
    for action, item in report["weak_actions"].items():
        print("==", action, {k: item[k] for k in ("train_videos", "train_sources", "train_segments", "train_seconds",
                                                 "heldout_videos", "heldout_windows", "heldout_correct")})
        print(" train", [(r["video"], r["segments"], r["seconds"]) for r in item["train"]])
        for row in item["heldout"]:
            print(" held", row["video"], row["windows"], row["correct"], row["recall"], row["true_class_mean_probability"],
                  row["predicted_as"], [(a, b) for a, b, _ in row["segments"]][:12])


if __name__ == "__main__":
    main()
