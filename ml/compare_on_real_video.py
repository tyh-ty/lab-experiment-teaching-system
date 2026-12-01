"""Offline v3 versus rgb+hand comparison on one real upload, judged against reviewed intervals.

Runs the served post-processing (experiment mask, smoothing, confidence, minimum duration) and
reports overlap with each reviewed interval. The reference is AI frame review of an already
inspected video: a real-scene diagnostic, not an independent accuracy measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import train_hand_context_model as hand
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, sharpen
from experiment_evaluation import build_protocol, evaluate_experiment
from predict_universal_video import MODEL_DIR, RGB_FPS, encode_video, load_members, recognize, restrict, smooth, window_times
from train_temporal_segmentation import allowed_for, window_head_probabilities

EXPERIMENT = "mechanics"
FRAME_QUALITY = 95


def write_frames(video: Path, directory: Path) -> int:
    """Same frame choice as encode_video, saved for the hand detector."""
    directory.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    index, saved = 0, 0
    while capture.grab():
        if index / fps + 1e-6 >= saved / RGB_FPS:
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("读取视频帧失败")
            cv2.imwrite(str(directory / f"frame_{saved:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, FRAME_QUALITY])
            saved += 1
        index += 1
    capture.release()
    return saved


def interval_rows(intervals: list[dict], times: np.ndarray, p: np.ndarray, observations: list[dict]) -> list[dict]:
    actions = semantic.ACTIONS
    rows = []
    for item in intervals:
        picked = (times >= item["start_s"]) & (times < item["end_s"])
        predicted = p[picked].argmax(1)
        overlap = sum(max(0.0, min(o["end"], item["end_s"]) - max(o["start"], item["start_s"]))
                      for o in observations if o["label"] == item["action"])
        rows.append({"interval": f"{item['start_s']}-{item['end_s']}", "action": item["action"], "windows": int(picked.sum()),
                     "window_recall": round(float((predicted == actions.index(item["action"])).mean()), 4) if picked.any() else None,
                     "evidence_seconds": round(overlap, 1), "interval_seconds": round(item["end_s"] - item["start_s"], 1)})
    return rows


def outside_seconds(intervals: list[dict], observations: list[dict]) -> dict:
    """Evidence seconds per action that fall outside every reviewed interval of that action."""
    result = {}
    for o in observations:
        inside = sum(max(0.0, min(o["end"], i["end_s"]) - max(o["start"], i["start_s"]))
                     for i in intervals if i["action"] == o["label"])
        result[o["label"]] = round(result.get(o["label"], 0.0) + o["end"] - o["start"] - inside, 1)
    return result


def judged(name: str, p: np.ndarray, times: np.ndarray, intervals: list[dict], allowed: list[str]) -> dict:
    actions = semantic.ACTIONS
    observations = recognize(p, times, actions, allowed)
    evaluation = evaluate_experiment(build_protocol(EXPERIMENT), observations, {"name": name})
    masked = smooth(restrict(p, actions, allowed))
    return {"intervals": interval_rows(intervals, times, masked, observations), "observations": observations,
            "evidence_outside_reviewed_intervals": outside_seconds(intervals, observations),
            "score": evaluation["overallScore"], "note": evaluation["scoringNote"],
            "steps": [{"name": s["name"], "score": s["score"]} for s in evaluation["steps"]]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("frames", "compare"), required=True)
    parser.add_argument("--work", type=Path, default=ROOT / "output/hand-crop-20261102/real-video")
    parser.add_argument("--model", type=Path, default=ROOT / "output/hand-crop-20261102/model")
    parser.add_argument("--temperature", type=Path, default=ROOT / "output/hand-crop-20261102/calibrated/temperature.json")
    parser.add_argument("--review", type=Path, default=ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json")
    args = parser.parse_args()
    review = json.loads(args.review.read_text(encoding="utf-8"))
    video_path, video_id = Path(review["video"]["path"]), review["video"]["id"]
    if args.stage == "frames":
        saved = write_frames(video_path, args.work / "frames_5fps")
        with (args.work / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir", "feature_frames"])
            writer.writeheader()
            writer.writerow({"video_id": video_id, "frames_dir": str(args.work / "frames_5fps"), "feature_frames": saved})
        print("frames", saved, flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgb = encode_video(video_path, device)
    times = window_times(len(rgb))
    video = {"id": video_id, "rgb": rgb, "times": times, "labels": np.zeros(len(times), np.int64)}
    inputs = hand.Inputs(args.work / "features", [video])
    with np.load(args.work / "features" / f"{video_id}.npz") as stored:
        present = float(stored["present"].mean())
    allowed = allowed_for(EXPERIMENT)
    # unknown 区间没有确认的动作，不参与比较；落在其中的证据归入“已核对区间之外”。
    intervals = [{"start_s": s["start_s"], "end_s": s["end_s"], "action": s["label_id"]}
                 for s in review["segments"] if s["label_id"] in semantic.ACTIONS]
    print("skipped", [(s["start_s"], s["end_s"], s["label_id"]) for s in review["segments"] if s["label_id"] not in semantic.ACTIONS])
    head_members, _ = load_members(MODEL_DIR, device)
    members = {arm: load_arm(args.model, arm, device) for arm in ("rgb", "hand")}
    temperature = json.loads(args.temperature.read_text(encoding="utf-8"))["temperature"]
    blend = np.mean([hand.probabilities(members[arm], inputs(video, arm), device) for arm in members], axis=0)
    report = {"video": video_id, "reference": "AI frame review, not teacher confirmed; already inspected video",
              "hand_support_share": round(present, 4), "windows": len(times), "allowed": allowed,
              "v3": judged("v3", window_head_probabilities(head_members, video, device), times, intervals, allowed),
              "candidate": judged("candidate", sharpen(blend, temperature), times, intervals, allowed)}
    (args.work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("v3", "candidate"):
        print(name, "score", report[name]["score"], report[name]["note"])
        for row in report[name]["intervals"]:
            print(" ", row)
        print("  outside", report[name]["evidence_outside_reviewed_intervals"])
        print("  observations", [(o["label"], o["start"], o["end"]) for o in report[name]["observations"]])
        print("  steps", report[name]["steps"])
    print("hand support", present)


if __name__ == "__main__":
    main()
