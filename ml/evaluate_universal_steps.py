"""Measure the served pipeline at step and score level on the held-out videos.

Uses the same masking, smoothing and evidence rules as the web service. Truth comes
from AI-reviewed labels, which mark only clear intervals, so an unlabelled operation
the model correctly finds counts here as a false detection.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import train_universal_semantic_model as semantic
from experiment_evaluation import MIN_EVIDENCE_SECONDS, build_protocol, evaluate_experiment
from lab_operation_image_probe import load_backbone
from predict_universal_video import MODEL_DIR, classify, load_members, recognize, restrict, smooth

EXPERIMENT_BY_VIDEO = {
    "BV1v54y147rC": "parallelogram", "BV1vq4y1d7Lf": "hooke_spring", "BV1xa1hYHE6C": "redox", "BV1do4y1f7vu": "electricity",
    "BV142421c7JZ": "optics", "BV1314y1V7WN": "cell", "BV1ScRTBTEsb": "enzyme", "BV1yc41167am": "organic",
    "BV1hm4y1h7mv": "precipitation", "BV1PE411T7dT": "thermodynamics", "titration-2-BV1j7411f7gv": "titration",
    "microscope-3-BV1uZ4y117Um": "microscope", "dna-6-BV1V17czpEgB": "dna",
}
WINDOWS_PER_SECOND = 10


def truth_seconds(video: dict, labels: list[str]) -> float:
    indices = [semantic.ACTIONS.index(label) for label in labels]
    return float(np.isin(video["labels"], indices).sum()) / WINDOWS_PER_SECOND


def evaluate_video(video: dict, experiment: str, members: list, device, actions: list[str]) -> dict:
    protocol = build_protocol(experiment)
    allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})
    probabilities, times = classify(video["rgb"], members, device)
    observations = recognize(probabilities, times, actions, allowed)
    evaluation = evaluate_experiment(protocol, observations, {"name": "universal"})
    rows, truth_earned, assessed = [], 0, 0
    for step in evaluation["steps"]:
        if not step["acceptedLabels"]:
            continue
        present = truth_seconds(video, step["acceptedLabels"]) >= MIN_EVIDENCE_SECONDS
        detected = bool(step["score"])
        truth_earned += step["maxScore"] if present else 0
        assessed += step["maxScore"]
        rows.append({"step": step["name"], "truth": present, "detected": detected})
    return {"video": video["id"], "experiment": experiment, "steps": rows,
            "auto_score": evaluation["overallScore"], "note": evaluation["scoringNote"],
            "label_score": round(truth_earned / assessed * 100) if assessed else None}


def summarize(results: list[dict]) -> dict:
    steps = [row for result in results for row in result["steps"]]
    hit = sum(row["truth"] and row["detected"] for row in steps)
    miss = sum(row["truth"] and not row["detected"] for row in steps)
    false = sum(row["detected"] and not row["truth"] for row in steps)
    reject = sum(not row["truth"] and not row["detected"] for row in steps)
    scored = [r for r in results if r["auto_score"] is not None and r["label_score"] is not None]
    gaps = [abs(r["auto_score"] - r["label_score"]) for r in scored]
    return {"steps": len(steps), "step_agreement": (hit + reject) / max(1, len(steps)),
            "detected_when_present": hit / max(1, hit + miss), "true_when_detected": hit / max(1, hit + false),
            "hit": hit, "miss": miss, "false": false, "reject": reject,
            "videos_scored": len(scored), "mean_score_gap": float(np.mean(gaps)) if gaps else None,
            "within_10_points": sum(gap <= 10 for gap in gaps)}


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    _, annotated = semantic.annotated_videos(backbone, device)
    _, pendulum = semantic.pendulum_videos(backbone, device)
    del backbone
    members, actions = load_members(MODEL_DIR, device)
    results = [evaluate_video(v, EXPERIMENT_BY_VIDEO[v["id"]], members, device, actions)
               for v in annotated if v["id"] in EXPERIMENT_BY_VIDEO]
    results += [evaluate_video(v, "mechanics", members, device, actions) for v in pendulum]
    report = {"model": MODEL_DIR.name, "summary": summarize(results), "videos": results}
    output = MODEL_DIR / "step-evaluation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    for result in results:
        wrong = [row["step"] + ("漏" if row["truth"] else "多") for row in result["steps"] if row["truth"] != row["detected"]]
        print(result["video"], result["experiment"], "auto", result["auto_score"], "label", result["label_score"], wrong, flush=True)


if __name__ == "__main__":
    main()
