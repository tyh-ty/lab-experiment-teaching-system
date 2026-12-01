"""Train-source OOF prior correction, frozen before held-out evaluation.

This is an offline candidate, not a change to the deployed recognizer.
Positive alpha boosts rare classes; negative alpha boosts frequent classes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/codex_accuracy_prior_20261102"
OOF = ROOT / "output/dinov2-20261102/model/oof.npz"
GRID = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)


def corrected(p: np.ndarray, prior: np.ndarray, alpha: float) -> np.ndarray:
    if alpha == 0:
        return p.copy()
    logits = np.log(np.maximum(p, 1e-12)) - alpha * np.log(prior)
    logits -= logits.max(axis=1, keepdims=True)
    result = np.exp(logits)
    return result / result.sum(axis=1, keepdims=True)


def metrics(y: np.ndarray, pred: np.ndarray, actions: list[str]) -> dict:
    rows = [{"action": a, "windows": int((y == c).sum()),
             "recall": float((pred[y == c] == c).mean())}
            for c, a in enumerate(actions) if (y == c).any()]
    return {"accuracy": float((y == pred).mean()),
            "macro_recall": float(np.mean([r["recall"] for r in rows])), "per_class": rows}


def digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def select() -> None:
    with np.load(OOF, allow_pickle=False) as data:
        y, p, folds = data["truth"], data["rgb"], data["fold"]
        actions = data["actions"].tolist()
        videos = data["video"]
    for video in np.unique(videos):
        if len(np.unique(folds[videos == video])) != 1:
            raise ValueError(f"Video spans folds: {video}")
    trials = []
    for alpha in GRID:
        pred = np.empty_like(y)
        per_fold = {}
        for fold in np.unique(folds):
            keep = folds == fold
            counts = np.bincount(y[~keep], minlength=len(actions)) + 1
            pred[keep] = corrected(p[keep], counts / counts.sum(), alpha).argmax(1)
            per_fold[str(fold)] = metrics(y[keep], pred[keep], actions)
        trials.append({"alpha": alpha, **metrics(y, pred, actions), "folds": per_fold})
    best = max(trials, key=lambda t: (t["accuracy"], t["macro_recall"], -abs(t["alpha"])))
    counts = np.bincount(y, minlength=len(actions)) + 1
    payload = {"alpha": best["alpha"], "prior": (counts / counts.sum()).tolist(),
               "actions": actions, "oof_sha256": hashlib.sha256(OOF.read_bytes()).hexdigest(),
               "objective": "pooled training-source OOF window accuracy; macro recall tie-break",
               "grid": GRID, "trials": trials}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump({"payload": payload, "sha256": digest(payload)}, stream, indent=2)
    print("Selected", best["alpha"], "OOF", best["accuracy"], "macro", best["macro_recall"], flush=True)


def heldout() -> None:
    import torch
    import evaluate_vjepa2_tiers as tiers
    import predict_universal_video as served
    import cv_postprocess as cv
    import cv_postprocess_run as post

    target = OUT / "report.json"
    if target.exists():
        raise FileExistsError("Held-out report already exists; parameters must not be retuned here")
    selected = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    payload = selected["payload"]
    if digest(payload) != selected["sha256"]:
        raise ValueError("Selection hash mismatch")
    if hashlib.sha256(OOF.read_bytes()).hexdigest() != payload["oof_sha256"]:
        raise ValueError("OOF changed after selection")
    if payload["actions"] != tiers.ACTIONS:
        raise ValueError("Action order mismatch")
    torch.set_num_threads(4)
    device = torch.device("cpu")
    _, annotated = tiers.semantic.annotated_videos(None, device)
    _, pendulum = tiers.semantic.pendulum_videos(None, device)
    upload = tiers.dino.real_video(ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json", device)
    heads, _ = served.load_members(served.MODEL_DIR, device)
    cache = {}

    def predict(video: dict, alpha: float) -> np.ndarray:
        key = id(video["rgb"]), len(video["times"])
        if key not in cache:
            cache[key] = tiers.window_head_probabilities(heads, video, device)
        return corrected(cache[key], np.asarray(payload["prior"]), alpha)

    report = {"selection_sha256": selected["sha256"], "alpha": payload["alpha"],
              "limitation": "Repeatedly inspected development holdout, not new independent generalization evidence.",
              "labels": "original unchanged", "results": {}}
    # Baseline is evaluated first. No candidate selection uses these results.
    for name, alpha in (("baseline", 0.0), ("prior_corrected", payload["alpha"])):
        fn = lambda video, a=alpha: predict(video, a)
        report["results"][name] = {}
        for setting, params in (("current_postprocess", cv.CURRENT), ("cv_postprocess", post.load_selection())):
            with cv.served_constants(params):
                item = tiers.tier_report(fn, annotated, pendulum, upload)
            report["results"][name][setting] = item
            print(name, setting, {k: item[k]["accuracy"] for k in ("pendulum_6", "pendulum_4", "other_15", "page_13")},
                  "steps", item["steps_19_videos"]["agree"], flush=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "heldout"))
    args = parser.parse_args()
    {"select": select, "heldout": heldout}[args.stage]()
