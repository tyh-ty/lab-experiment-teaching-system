"""Rebuild three-fold RGB OOF after joining confirmed content-source clusters.

Reads training-only cached features and labels; never loads/evaluates holdout videos.
The prior candidate is frozen at the previous selection, not searched again.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import evaluate_codex_accuracy as prior
import train_universal_semantic_model as semantic
from train_hand_context_model import fit_arm, probabilities
from train_temporal_segmentation import SAME_SERIES, SEED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/codex_accuracy_prior_20261102/clean_oof"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
PAIRS = ROOT / "output/data-quality-20261102-zcode/duplicate-video-pairs.csv"
CLUSTERS = (
    ("BV13HmhBxELP", "BV1dHo6BUEQG", "BV1t54y1j7pr"),
    ("BV16Q7wzTEHB", "BV12c411S7Hw", "BV1WmUHYcEtt"),
)


def scores(y: np.ndarray, p: np.ndarray, folds: np.ndarray, alpha: float, actions: list[str]) -> dict:
    predicted = np.empty_like(y)
    rows = {}
    for fold in range(3):
        held = folds == fold
        counts = np.bincount(y[~held], minlength=len(actions)) + 1
        predicted[held] = prior.corrected(p[held], counts / counts.sum(), alpha).argmax(1)
        rows[str(fold)] = prior.metrics(y[held], predicted[held], actions)
    return {**prior.metrics(y, predicted, actions), "folds": rows}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "report.json").exists():
        raise FileExistsError("Completed report exists; choose a fresh OUT to repeat")
    with np.load(prior.OOF, allow_pickle=False) as stored:
        old = {key: stored[key] for key in ("truth", "rgb", "fold", "video", "time", "actions")}
    selected = json.loads((prior.OUT / "selection.json").read_text(encoding="utf-8"))
    if prior.digest(selected["payload"]) != selected["sha256"]:
        raise ValueError("Prior selection hash mismatch")
    if hashlib.sha256(prior.OOF.read_bytes()).hexdigest() != selected["payload"]["oof_sha256"]:
        raise ValueError("Old OOF changed since selection")
    alpha = selected["payload"]["alpha"]
    actions = old["actions"].tolist()
    if actions != semantic.ACTIONS or actions != selected["payload"]["actions"]:
        raise ValueError("Action order mismatch")
    with SPLIT.open(encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    if {r["video_id"] for r in rows} != set(old["video"].tolist()):
        raise ValueError("Training split does not match old OOF videos")
    # Keep established grouping and add only ZCode's confirmed two content clusters.
    parent = {r["source"]: r["source"] for r in rows}

    def find(source: str) -> str:
        parent.setdefault(source, source)
        if parent[source] != source:
            parent[source] = find(parent[source])
        return parent[source]

    for cluster in (*CLUSTERS, SAME_SERIES):
        root = min(cluster)
        for source in cluster:
            parent[find(source)] = find(root)
    groups = defaultdict(list)
    for row in rows:
        groups[find(row["source"])].append(row)
    manifest = []
    new_folds = np.empty_like(old["fold"])
    for cluster, members in sorted(groups.items()):
        ids = [r["video_id"] for r in members]
        mask = np.isin(old["video"], ids)
        # Retain the old assignments wherever possible: largest-window old fold wins.
        fold = int(np.bincount(old["fold"][mask], minlength=3).argmax())
        new_folds[mask] = fold
        for row in members:
            picked = old["video"] == row["video_id"]
            old_folds = np.unique(old["fold"][picked])
            if len(old_folds) != 1 or int(picked.sum()) != int(row["windows"]):
                raise ValueError(f"Old OOF mismatch: {row['video_id']}")
            manifest.append({"video": row["video_id"], "source": row["source"], "content_cluster": cluster,
                             "old_fold": int(old_folds[0]), "new_fold": fold, "windows": int(picked.sum())})
    for cluster in groups:
        ids = [r["video_id"] for r in groups[cluster]]
        if len(np.unique(new_folds[np.isin(old["video"], ids)])) != 1:
            raise ValueError("Content cluster crosses folds")
    fold_path = OUT / "folds.csv"
    if fold_path.exists():
        with fold_path.open(encoding="utf-8", newline="") as stream:
            saved = list(csv.DictReader(stream))
        if saved != [{k: str(v) for k, v in r.items()} for r in manifest]:
            raise ValueError("Resume fold manifest differs")
    else:
        with fold_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
    print("Frozen folds", [int((new_folds == f).sum()) for f in range(3)],
          "changed", [r for r in manifest if r["old_fold"] != r["new_fold"]], flush=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load only training IDs from old OOF and cached RGB. No holdout loaders called.
    videos = []
    features = {}
    for row in rows:
        key = row["video_id"]
        mask = old["video"] == key
        video = {"id": key, "source": row["source"], "labels": old["truth"][mask],
                 "times": old["time"][mask], "rgb": np.load(semantic.CACHE / f"{key}.npy")}
        label_time_bytes = video["labels"].tobytes() + video["times"].tobytes()
        if hashlib.sha256(label_time_bytes).hexdigest() != row["labels_sha256"]:
            raise ValueError(f"Training labels differ: {key}")
        features[key] = semantic.window_inputs(video, semantic.ARM)
        videos.append(video)

    def inputs(video: dict, arm: str) -> np.ndarray:
        return features[video["id"]]

    predicted = np.empty_like(old["rgb"])
    fold_by_id = {r["video"]: r["new_fold"] for r in manifest}
    for fold in range(3):
        target = OUT / f"fold-{fold}.npz"
        held = new_folds == fold
        if target.exists():
            with np.load(target, allow_pickle=False) as checkpoint:
                if not np.array_equal(checkpoint["indices"], np.flatnonzero(held)):
                    raise ValueError("Resume checkpoint indices differ")
                predicted[held] = checkpoint["rgb"]
            continue
        inner = [v for v in videos if fold_by_id[v["id"]] != fold]
        # Original sampler/source weights are preserved to isolate the fold change.
        member = fit_arm(inner, inputs, "rgb", device, SEED + fold)
        for video in (v for v in videos if fold_by_id[v["id"]] == fold):
            mask = old["video"] == video["id"]
            predicted[mask] = probabilities([member], inputs(video, "rgb"), device)
        np.savez_compressed(target, indices=np.flatnonzero(held), rgb=predicted[held])
        print("Retrained fold", fold, "device", device, flush=True)
    if not np.isfinite(predicted).all() or not np.allclose(predicted.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid OOF probabilities")
    np.savez_compressed(OUT / "oof.npz", truth=old["truth"], video=old["video"], time=old["time"],
                        actions=old["actions"], fold=new_folds, rgb=predicted)
    report = {"alpha_frozen": alpha, "selection_sha256": selected["sha256"], "device": str(device),
              "folds": 3, "seed": SEED, "windows": len(old["truth"]), "videos": len(rows),
              "source_count_before": len({r["source"] for r in rows}), "content_groups_after": len(groups),
              "confirmed_clusters": CLUSTERS, "preserved_series_group": SAME_SERIES,
              "changed_videos": [r for r in manifest if r["old_fold"] != r["new_fold"]],
              "training_sampler": "Original source-based weights unchanged; only OOF exclusion uses content clusters",
              "folds_sha256": hashlib.sha256(fold_path.read_bytes()).hexdigest(),
              "duplicate_evidence_sha256": hashlib.sha256(PAIRS.read_bytes()).hexdigest(), "results": {}}
    for name, p, fold in (("old_oof", old["rgb"], old["fold"]), ("clean_oof", predicted, new_folds)):
        report["results"][name] = {"baseline": scores(old["truth"], p, fold, 0.0, actions),
                                   "frozen_prior": scores(old["truth"], p, fold, alpha, actions)}
    with (OUT / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    for name, result in report["results"].items():
        print(name, {key: (value["accuracy"], value["macro_recall"]) for key, value in result.items()}, flush=True)


if __name__ == "__main__":
    main()
