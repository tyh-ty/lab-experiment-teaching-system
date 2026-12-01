"""Independent recomputation of the v3 + DINOv2 late blend, with metrics written from scratch.

Read-only, CPU only, no training. Besides the claimed 0.58 weight it asks which weight the
training-source out-of-fold predictions alone would choose, using the RGB head as v3's stand-in.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import evaluate_universal_steps as steps
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, match_temperature, sharpen
from compare_on_real_video import judged
from predict_universal_video import MODEL_DIR, load_members, restrict, window_times
from train_hand_context_model import probabilities
from train_temporal_segmentation import SUSPECT_SOURCES, allowed_for, window_head_probabilities

ACTIONS = semantic.ACTIONS
CLAIMED_WEIGHT, CLAIMED_TEMPERATURE = 0.58, 0.9
WEIGHTS = np.round(np.arange(0, 1.001, 0.02), 2)
OBSERVE_INTERVAL = (99.8, 143.0)
PENDULUM_ACTIONS = sorted(set(semantic.PENDULUM_TO_ACTION.values()))


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    return float((p.argmax(1) == y).mean())


def macro(y: np.ndarray, p: np.ndarray) -> float:
    predicted = p.argmax(1)
    return float(np.mean([(predicted[y == c] == c).mean() for c in np.unique(y)]))


def oof_weight_choice(path: Path) -> dict:
    with np.load(path) as stored:
        y, rgb, dino_p, hand_p = stored["truth"], stored["rgb"], stored["dino"], stored["dinohand"]
    candidate = (dino_p + hand_p) / 2
    rows = []
    for weight in WEIGHTS:
        p = (1 - weight) * rgb + weight * candidate
        rows.append({"weight_dino": float(weight), "accuracy": accuracy(y, p), "macro_recall": macro(y, p)})
    best = max(rows, key=lambda row: row["macro_recall"])
    best_accuracy = max(rows, key=lambda row: row["accuracy"])
    blend = (1 - best["weight_dino"]) * rgb + best["weight_dino"] * candidate
    return {"rows": rows, "by_macro_recall": best, "by_accuracy": best_accuracy,
            "at_claimed": next(row for row in rows if row["weight_dino"] == CLAIMED_WEIGHT),
            "temperature_for_best": match_temperature(blend, rgb)}


def table(name: str, videos: list[dict], outputs: dict[str, np.ndarray], restricted: bool = False) -> dict:
    y = np.concatenate([v["labels"] for v in videos])
    p = np.concatenate([outputs[v["id"]] for v in videos])
    return {"scope": name, "videos": len(videos), "windows": int(len(y)), "correct": int((p.argmax(1) == y).sum()),
            "accuracy": accuracy(y, p), "macro_recall": macro(y, p), "restricted": restricted}


def page_mask(video: dict, p: np.ndarray, is_pendulum: bool) -> np.ndarray:
    experiment = "mechanics" if is_pendulum else steps.EXPERIMENT_BY_VIDEO[video["id"]]
    return restrict(p, ACTIONS, allowed_for(experiment))


def bench_mask(p: np.ndarray) -> np.ndarray:
    keep = [ACTIONS.index(action) for action in PENDULUM_ACTIONS]
    masked = np.zeros_like(p)
    masked[:, keep] = p[:, keep]
    return masked


def confusion_count(y: np.ndarray, p: np.ndarray, truth: str, predicted: str) -> int:
    return int(((y == ACTIONS.index(truth)) & (p.argmax(1) == ACTIONS.index(predicted))).sum())


def step_results(fn, annotated: list[dict], pendulum: list[dict]) -> dict:
    def classify(rgb: np.ndarray, _members, _device) -> tuple[np.ndarray, np.ndarray]:
        times = window_times(len(rgb))
        return fn({"rgb": rgb, "times": times}), times

    steps.classify = classify
    rows = [steps.evaluate_video(v, steps.EXPERIMENT_BY_VIDEO[v["id"]], [], torch.device("cpu"), ACTIONS)
            for v in annotated if v["id"] in steps.EXPERIMENT_BY_VIDEO]
    rows += [steps.evaluate_video(v, "mechanics", [], torch.device("cpu"), ACTIONS) for v in pendulum]
    return {row["video"]: row for row in rows}


def step_summary(rows: dict) -> dict:
    flat = [(video, s) for video, row in rows.items() for s in row["steps"]]
    agree = sum(s["truth"] == s["detected"] for _, s in flat)
    pendulum = [(v, s) for v, s in flat if rows[v]["experiment"] == "mechanics"]
    return {"agree": agree, "total": len(flat), "pendulum_agree": sum(s["truth"] == s["detected"] for _, s in pendulum),
            "pendulum_total": len(pendulum), "hit": sum(s["truth"] and s["detected"] for _, s in flat),
            "miss": sum(s["truth"] and not s["detected"] for _, s in flat),
            "false": sum(s["detected"] and not s["truth"] for _, s in flat),
            "scored": sum(row["auto_score"] is not None for row in rows.values())}


def gap(rows: dict, videos: list[str]) -> float:
    return float(np.mean([abs(rows[v]["auto_score"] - rows[v]["label_score"]) for v in videos]))


def evidence_inside(observations: list[dict], start: float, end: float) -> dict:
    result = {}
    for o in observations:
        seconds = max(0.0, min(o["end"], end) - max(o["start"], start))
        if seconds:
            result[o["label"]] = round(result.get(o["label"], 0.0) + seconds, 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/dinov2-20261102")
    parser.add_argument("--output", type=Path, default=ROOT / "output/blend-audit-20261102-claude")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    choice = oof_weight_choice(args.work / "model/oof.npz")
    (args.output / "oof-weight-choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print("oof best", choice["by_macro_recall"], choice["by_accuracy"], choice["at_claimed"], choice["temperature_for_best"], flush=True)

    annotated_train, annotated = semantic.annotated_videos(None, device)
    pendulum_train, pendulum = semantic.pendulum_videos(None, device)
    train_count = len(annotated_train) + len(pendulum_train)
    inputs = dino.Inputs(args.work / "features", ROOT / "output/hand-crop-20261102/features", annotated + pendulum)
    members = {arm: load_arm(args.work / "candidate", arm, device) for arm in ("dino", "dinohand")}
    head, _ = load_members(MODEL_DIR, device)

    def v3(video: dict) -> np.ndarray:
        return window_head_probabilities(head, video, device)

    def dino_only(video: dict) -> np.ndarray:
        return np.mean([probabilities(members[arm], inputs(video, arm), device) for arm in members], axis=0)

    cv_weight, cv_temperature = choice["by_macro_recall"]["weight_dino"], choice["temperature_for_best"]["temperature"]
    models = {
        "v3": v3,
        "dino": lambda v: sharpen(dino_only(v), CLAIMED_TEMPERATURE),
        "blend_0.58": lambda v: sharpen((1 - CLAIMED_WEIGHT) * v3(v) + CLAIMED_WEIGHT * dino_only(v), CLAIMED_TEMPERATURE),
        "blend_cv": lambda v: sharpen((1 - cv_weight) * v3(v) + cv_weight * dino_only(v), cv_temperature),
    }
    tests = annotated + pendulum
    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in steps.EXPERIMENT_BY_VIDEO]
    clean = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    report, per_video = {"split": {"train": train_count, "heldout": len(tests)}}, {}
    for name, fn in models.items():
        raw = {v["id"]: fn(v) for v in tests}
        bench = {v["id"]: bench_mask(raw[v["id"]]) for v in pendulum}
        page = {v["id"]: page_mask(v, raw[v["id"]], False) for v in mapped}
        rows = step_results(fn, annotated, pendulum)
        report[name] = {"pendulum": table("pendulum", pendulum, bench), "pendulum_clean": table("clean", clean, bench),
                        "other": table("other", independent, raw), "page": table("page", mapped, page, True),
                        "steps": step_summary(rows), "rows": rows,
                        "drip_to_pour": {v["id"]: {"drip": int((v["labels"] == ACTIONS.index("drip_titrate")).sum()),
                                                   "to_pour_raw": confusion_count(v["labels"], raw[v["id"]], "drip_titrate", "pour_transfer"),
                                                   "to_pour_page": confusion_count(v["labels"], page[v["id"]], "drip_titrate", "pour_transfer")}
                                         for v in mapped if (v["labels"] == ACTIONS.index("drip_titrate")).any()},
                        "weak": {a: float((np.concatenate([raw[v["id"]] for v in independent]).argmax(1)[np.concatenate([v["labels"] for v in independent]) == ACTIONS.index(a)] == ACTIONS.index(a)).mean())
                                 for a in ("wire_connect", "pull_scale", "heat", "weigh", "drip_titrate")}}
        for video in tests:
            is_pendulum = video in pendulum
            unmasked = bench[video["id"]] if is_pendulum else raw[video["id"]]
            per_video.setdefault(video["id"], {"windows": len(video["labels"]), "kind": "pendulum" if is_pendulum else "other"})
            per_video[video["id"]][name] = accuracy(video["labels"], unmasked)
            if video["id"] in page:
                per_video[video["id"]][f"{name}_page"] = accuracy(video["labels"], page[video["id"]])
        print("done", name, {k: round(report[name][k]["accuracy"] * 100, 2) for k in ("pendulum", "pendulum_clean", "other", "page")},
              report[name]["steps"], flush=True)
    all_scored = [set(v for v, r in report[n]["rows"].items() if r["auto_score"] is not None) for n in models]
    common = sorted(set.intersection(*all_scored))
    report["gap_on_common_videos"] = {"videos": len(common), **{n: gap(report[n]["rows"], common) for n in models}}

    upload = dino.real_video(ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json", device)
    inputs.add(upload, args.work / "real-video-features", ROOT / "output/hand-crop-20261102/real-video/features")
    allowed = allowed_for("mechanics")
    report["upload"] = {}
    for name, fn in models.items():
        result = judged(name, fn(upload), upload["times"], upload["intervals"], allowed)
        result["during_observe_phase"] = evidence_inside(result["observations"], *OBSERVE_INTERVAL)
        report["upload"][name] = result
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    columns = ["video", "kind", "windows", "v3", "dino", "blend_0.58", "blend_cv", "v3_page", "dino_page", "blend_0.58_page", "blend_cv_page"]
    with (args.output / "per-video.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for video, row in per_video.items():
            writer.writerow({"video": video, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}})
    print("gap", report["gap_on_common_videos"], flush=True)
    for name, item in report["upload"].items():
        print(name, item["score"], item["evidence_outside_reviewed_intervals"], item["during_observe_phase"],
              [(o["label"], o["start"], o["end"]) for o in item["observations"]],
              [(r["action"], r["window_recall"], r["evidence_seconds"]) for r in item["intervals"]], flush=True)
    for name in models:
        print(name, report[name]["drip_to_pour"], {k: round(v, 3) for k, v in report[name]["weak"].items()}, flush=True)


if __name__ == "__main__":
    main()
