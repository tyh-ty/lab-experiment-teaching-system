"""One frozen regularization candidate on existing content-cluster-isolated OOF.

Only dropout changes (0.7 -> 0.5). No holdout or Tier-1 data is loaded.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import evaluate_codex_accuracy as measure
import numpy as np
import torch
import train_universal_action_model as training
import train_universal_semantic_model as semantic
from safetensors.torch import save_file
from train_hand_context_model import fit_arm, probabilities
from train_temporal_segmentation import SEED

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "output/codex_accuracy_prior_20261102/clean_oof"
OUT = ROOT / "output/codex_accuracy_prior_20261102/dropout_candidate_20261103"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(y: np.ndarray, p: np.ndarray, ids: np.ndarray, folds: np.ndarray, actions: list[str]) -> dict:
    pred = p.argmax(1)
    videos = {str(v): measure.metrics(y[ids == v], pred[ids == v], actions) for v in np.unique(ids)}
    return {**measure.metrics(y, pred, actions), "video_mean_accuracy": float(np.mean([v["accuracy"] for v in videos.values()])),
            "video_mean_macro_recall": float(np.mean([v["macro_recall"] for v in videos.values()])),
            "videos": videos,
            "folds": {str(f): measure.metrics(y[folds == f], pred[folds == f], actions) for f in range(3)}}


def summarize_completed() -> None:
    """Paired cluster bootstrap conditional on the already-frozen OOF predictions."""
    with np.load(OUT / "oof.npz", allow_pickle=False) as data:
        ids, y, candidate = data["video"], data["truth"], data["rgb"].argmax(1)
        classes = len(data["actions"])
    with np.load(WORK / "oof.npz", allow_pickle=False) as data:
        if not np.array_equal(data["video"], ids) or not np.array_equal(data["truth"], y):
            raise ValueError("Paired OOF rows differ")
        baseline = data["rgb"].argmax(1)
    with (WORK / "folds.csv").open(encoding="utf-8", newline="") as stream:
        mapping = {r["video"]: r["content_cluster"] for r in csv.DictReader(stream)}
    groups = np.asarray([mapping[v] for v in ids])
    keys = np.unique(groups)
    count, old_hit, new_hit = [], [], []
    for key in keys:
        mask = groups == key
        count.append(np.bincount(y[mask], minlength=classes))
        old_hit.append(np.bincount(y[mask & (baseline == y)], minlength=classes))
        new_hit.append(np.bincount(y[mask & (candidate == y)], minlength=classes))
    count, old_hit, new_hit = np.asarray(count), np.asarray(old_hit), np.asarray(new_hit)
    deltas = []
    rng = np.random.default_rng(20261103)
    for _ in range(2000):
        weights = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))
        n, old, new = weights @ count, weights @ old_hit, weights @ new_hit
        present = n > 0
        deltas.append([(new.sum() - old.sum()) / n.sum(), np.mean((new[present] - old[present]) / n[present])])
    deltas = np.asarray(deltas)
    result = {"clusters": len(keys), "resamples": len(deltas), "seed": 20261103,
              "micro_delta_ci95": np.quantile(deltas[:, 0], [0.025, 0.975]).tolist(),
              "macro_delta_ci95": np.quantile(deltas[:, 1], [0.025, 0.975]).tolist(),
              "limitation": "Conditional on fixed training OOF predictions; not new-source testing or model-refit uncertainty"}
    target = OUT / "cluster_bootstrap.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "report.json").exists():
        raise FileExistsError("Completed report exists; use a new OUT to repeat")
    with np.load(WORK / "oof.npz", allow_pickle=False) as stored:
        ids, times, y, baseline, folds = (stored[k] for k in ("video", "time", "truth", "rgb", "fold"))
        actions = stored["actions"].tolist()
    with SPLIT.open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "train"]
    if set(ids.tolist()) != {r["video_id"] for r in rows} or actions != semantic.ACTIONS:
        raise ValueError("Training data or action order differs")
    with (WORK / "folds.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if {r["video"] for r in manifest} != set(ids.tolist()):
        raise ValueError("Fold manifest video set differs")
    for row in manifest:
        expected = np.unique(folds[ids == row["video"]])
        if expected.tolist() != [int(row["new_fold"])]:
            raise ValueError("Fold manifest differs from OOF fold assignments")
    for cluster in {r["content_cluster"] for r in manifest}:
        if len({r["new_fold"] for r in manifest if r["content_cluster"] == cluster}) != 1:
            raise ValueError("Content cluster crosses folds")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = {"baseline_oof_sha256": sha(WORK / "oof.npz"), "folds_sha256": sha(WORK / "folds.csv"),
            "baseline_config": training.CONFIG.copy(), "candidate_config": {**training.CONFIG, "dropout": 0.5},
            "epochs": training.EPOCHS, "seed": SEED, "device": str(device), "candidate_count": 1,
            "objective": "diagnostic OOF macro recall with micro/per-class tradeoffs; no holdout selection"}
    spec_path = OUT / "frozen_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text(encoding="utf-8")) != spec:
            raise ValueError("Frozen training specification differs on resume")
    else:
        with spec_path.open("x", encoding="utf-8") as stream:
            json.dump(spec, stream, indent=2)
    print("Frozen single candidate", spec, flush=True)
    torch.set_num_threads(4)
    features = {}
    videos = []
    for row in rows:
        key = row["video_id"]
        mask = ids == key
        if len(np.unique(folds[mask])) != 1:
            raise ValueError("Video crosses folds")
        if hashlib.sha256(y[mask].tobytes() + times[mask].tobytes()).hexdigest() != row["labels_sha256"]:
            raise ValueError("Training labels/times differ")
        rgb_path = semantic.CACHE / f"{key}.npy"
        video = {"id": key, "source": row["source"], "labels": y[mask], "times": times[mask],
                 "rgb": np.load(rgb_path)}
        features[key] = semantic.window_inputs(video, semantic.ARM)
        videos.append(video)

    def inputs(video: dict, arm: str) -> np.ndarray:
        return features[video["id"]]

    output = np.empty_like(baseline)
    fold_by_id = {r["video"]: int(r["new_fold"]) for r in manifest}
    for fold in range(3):
        mask = folds == fold
        checkpoint = OUT / f"fold-{fold}.npz"
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as cache:
                if not np.array_equal(cache["indices"], np.flatnonzero(mask)):
                    raise ValueError("Checkpoint rows differ")
                output[mask] = cache["rgb"]
            continue
        original = training.CONFIG.copy()
        try:
            training.CONFIG.update(spec["candidate_config"])
            member = fit_arm([v for v in videos if fold_by_id[v["id"]] != fold], inputs, "rgb", device, SEED + fold)
        finally:
            training.CONFIG.clear()
            training.CONFIG.update(original)
        for video in (v for v in videos if fold_by_id[v["id"]] == fold):
            output[ids == video["id"]] = probabilities([member], inputs(video, "rgb"), device)
        model, mean, std = member
        save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(OUT / f"fold-{fold}.safetensors"))
        np.savez_compressed(checkpoint, indices=np.flatnonzero(mask), rgb=output[mask], mean=mean, std=std)
        print("Completed fold", fold, flush=True)
    if training.CONFIG != spec["baseline_config"]:
        raise ValueError("Training configuration was not restored")
    if not np.isfinite(output).all() or not np.allclose(output.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid candidate probabilities")
    np.savez_compressed(OUT / "oof.npz", rgb=output, truth=y, time=times, video=ids, fold=folds, actions=np.asarray(actions))
    report = {"spec": spec, "spec_sha256": sha(spec_path), "windows": len(y), "videos": len(videos),
              "baseline": score(y, baseline, ids, folds, actions), "candidate": score(y, output, ids, folds, actions)}
    with (OUT / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print({name: {k: report[name][k] for k in ("accuracy", "macro_recall", "video_mean_accuracy", "video_mean_macro_recall")}
           for name in ("baseline", "candidate")}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1:] == ["summary"]:
        summarize_completed()
    else:
        raise SystemExit("Usage: codex_train_loss_candidate.py [summary]")
