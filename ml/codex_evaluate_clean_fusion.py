"""Fixed 0.58 fusion versus v3 on content-cluster-isolated training OOF only.

Refit DINO/global and DINO/hand fold heads; never use full-training heads on OOF.
No heldout/Tier-1 predictions, hyperparameter search or production configuration writes.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import predict_universal_video as served
import torch
import train_universal_action_model as training
import train_universal_semantic_model as semantic
from blend_defaults import load_defaults
from codex_train_loss_candidate import score
from safetensors.torch import save_file
from train_hand_context_model import fit_arm, hand_inputs, probabilities
from train_temporal_segmentation import SEED

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "output/codex_accuracy_prior_20261102/clean_oof"
OUT = ROOT / "output/codex_accuracy_prior_20261102/fusion_clean_oof_20261103/verified_inputs"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
FEATURES = ROOT / "output/dinov2-20261102/features"
EXCLUDED_SOURCES = {"BV1dHo6BUEQG", "BV1t54y1j7pr", "BV12c411S7Hw", "BV1WmUHYcEtt"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cluster_statistics(y: np.ndarray, old: np.ndarray, new: np.ndarray, groups: np.ndarray,
                       classes: int, seed: int = 20261103, draws: int = 2000, permutations: int = 5000) -> dict:
    if not len(y) or len(old) != len(y) or len(new) != len(y) or len(groups) != len(y):
        raise ValueError("Paired nonempty arrays of equal length are required")
    keys = np.unique(groups)
    counts, old_hits, new_hits = [], [], []
    for key in keys:
        mask = groups == key
        counts.append(np.bincount(y[mask], minlength=classes))
        old_hits.append(np.bincount(y[mask & (old == y)], minlength=classes))
        new_hits.append(np.bincount(y[mask & (new == y)], minlength=classes))
    counts, old_hits, new_hits = np.asarray(counts), np.asarray(old_hits), np.asarray(new_hits)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))
        n, delta = weights @ counts, weights @ (new_hits - old_hits)
        present = n > 0
        deltas.append([delta.sum() / n.sum(), np.mean(delta[present] / n[present])])
    deltas = np.asarray(deltas)
    n = counts.sum(0)
    present = n > 0
    difference = new_hits - old_hits
    observed = np.asarray([difference.sum() / n.sum(), np.mean(difference.sum(0)[present] / n[present])])
    at_least = np.zeros(2, dtype=int)
    for _ in range(permutations):
        delta = rng.choice((-1, 1), size=len(keys)) @ difference
        statistic = np.asarray([delta.sum() / n.sum(), np.mean(delta[present] / n[present])])
        at_least += np.abs(statistic) >= np.abs(observed) - 1e-15
    return {"groups": len(keys), "bootstrap_draws": draws, "permutations": permutations, "seed": seed,
            "micro_delta": float(observed[0]), "macro_delta": float(observed[1]),
            "micro_ci95": np.quantile(deltas[:, 0], [0.025, 0.975]).tolist(),
            "macro_ci95": np.quantile(deltas[:, 1], [0.025, 0.975]).tolist(),
            "micro_permutation_p": float((at_least[0] + 1) / (permutations + 1)),
            "macro_permutation_p": float((at_least[1] + 1) / (permutations + 1)),
            "limitation": "Conditional on fixed OOF predictions; shared fold-training and frozen-encoder uncertainty not estimated"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "report.json").exists():
        raise FileExistsError("Completed report exists; use a fresh OUT")
    defaults = load_defaults()
    if asdict(defaults) != {"mode": "v3_dino_blend", "blend_weight": 0.58,
                            "temperature": 0.9, "redox_bg_adaptive": False}:
        raise ValueError("This frozen experiment requires the user-selected 0.58/T=0.9 default")
    with np.load(WORK / "oof.npz", allow_pickle=False) as data:
        ids, y, times, folds, rgb = (data[k] for k in ("video", "truth", "time", "fold", "rgb"))
        actions = data["actions"].tolist()
    split_bytes = SPLIT.read_bytes()
    rows = [r for r in csv.DictReader(io.StringIO(split_bytes.decode("utf-8-sig"))) if r["split"] == "train"]
    with (WORK / "folds.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    if actions != semantic.ACTIONS or {r["video_id"] for r in rows} != set(ids.tolist()):
        raise ValueError("Training vocabulary/video set differs from baseline")
    if {r["video"] for r in manifest} != set(ids.tolist()):
        raise ValueError("Fold manifest video set differs")
    for row in manifest:
        if np.unique(folds[ids == row["video"]]).tolist() != [int(row["new_fold"])]:
            raise ValueError("OOF folds differ from the content-cluster manifest")
    for cluster in {r["content_cluster"] for r in manifest}:
        if len({r["new_fold"] for r in manifest if r["content_cluster"] == cluster}) != 1:
            raise ValueError("A content cluster crosses folds")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = {"defaults": asdict(defaults), "baseline_sha256": sha(WORK / "oof.npz"),
            "folds_sha256": sha(WORK / "folds.csv"), "training_config": training.CONFIG.copy(),
            "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
            "feature_npz_sha256": {r["video_id"]: sha(FEATURES / f"{r['video_id']}.npz") for r in rows},
            "default_model_config_sha256": sha(ROOT / "ml/config/action-model-default.json"),
            "epochs": training.EPOCHS, "seed": SEED, "device": str(device), "heads_per_arm_per_fold": 1,
            "primary_excluded_sources": sorted(EXCLUDED_SOURCES),
            "selection": "None. Fixed .58 and .9 from current user-selected default; head-OOF diagnostic only",
            "source_code_sha256": {name: sha(ROOT / "ml" / name) for name in (
                "train_hand_context_model.py", "train_universal_action_model.py", "train_universal_semantic_model.py",
                "improve_pendulum_action_model.py", "predict_universal_video.py", "blend_defaults.py")}}
    spec_path = OUT / "frozen_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text(encoding="utf-8")) != spec:
            raise ValueError("Frozen specification differs on resume")
    else:
        with spec_path.open("x", encoding="utf-8") as stream:
            json.dump(spec, stream, indent=2)
    spec_hash = sha(spec_path)
    torch.set_num_threads(4)
    videos, features = [], {}
    for row in rows:
        key = row["video_id"]
        mask = ids == key
        if hashlib.sha256(y[mask].tobytes() + times[mask].tobytes()).hexdigest() != row["labels_sha256"]:
            raise ValueError(f"Training labels or times differ: {key}")
        feature_bytes = (FEATURES / f"{key}.npz").read_bytes()
        if hashlib.sha256(feature_bytes).hexdigest() != spec["feature_npz_sha256"][key]:
            raise ValueError(f"Feature file changed after freezing: {key}")
        with np.load(io.BytesIO(feature_bytes), allow_pickle=False) as data:
            global_rgb, hand, present = data["global"], data["hand"], data["present"]
        frames = int(row["feature_frames"])
        if global_rgb.shape != (frames, 1536) or hand.shape != (frames, 768) or present.shape != (frames,):
            raise ValueError(f"Misaligned feature dimensions: {key}")
        features[key] = {"dino": semantic.window_inputs({"rgb": global_rgb, "times": times[mask]}, semantic.ARM),
                         "dinohand": hand_inputs(frames, times[mask], hand, present)}
        if any(not np.isfinite(x).all() for x in features[key].values()):
            raise ValueError(f"Nonfinite features: {key}")
        videos.append({"id": key, "source": row["source"], "labels": y[mask]})
    fold_by_id = {r["video"]: int(r["new_fold"]) for r in manifest}

    def inputs(video: dict, arm: str) -> np.ndarray:
        return features[video["id"]][arm]

    output = {arm: np.empty_like(rgb) for arm in ("dino", "dinohand")}
    for fold in range(3):
        mask = folds == fold
        inner = [v for v in videos if fold_by_id[v["id"]] != fold]
        outer = [v for v in videos if fold_by_id[v["id"]] == fold]
        for arm, arm_output in output.items():
            path = OUT / f"{arm}-fold-{fold}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as cache:
                    if str(cache["spec_sha256"]) != spec_hash or not np.array_equal(cache["indices"], np.flatnonzero(mask)):
                        raise ValueError("Checkpoint does not match frozen inputs")
                    arm_output[mask] = cache["probabilities"]
                continue
            member = fit_arm(inner, inputs, arm, device, SEED + fold)
            for video in outer:
                arm_output[ids == video["id"]] = probabilities([member], inputs(video, arm), device)
            model, mean, std = member
            save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(OUT / f"{arm}-fold-{fold}.safetensors"))
            np.savez_compressed(path, spec_sha256=np.asarray(spec_hash), indices=np.flatnonzero(mask),
                                probabilities=arm_output[mask], mean=mean, std=std)
            print("Trained", fold, arm, flush=True)
    for arm, p in {"rgb": rgb, **output}.items():
        if p.shape != (len(y), len(actions)) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise ValueError(f"Invalid OOF probabilities: {arm}")
    fused, effective = served.blend_probabilities(rgb, (output["dino"] + output["dinohand"]) / 2,
                                                 weight_dino=defaults.blend_weight, temperature=defaults.temperature,
                                                 redox_bg_adaptive=defaults.redox_bg_adaptive)
    clusters_by_id = {r["video"]: r["content_cluster"] for r in manifest}
    clusters = np.asarray([clusters_by_id[v] for v in ids])
    excluded_ids = [r["video_id"] for r in rows if r["source"] in EXCLUDED_SOURCES]
    primary = ~np.isin(ids, excluded_ids)
    np.savez_compressed(OUT / "oof.npz", rgb=rgb, dino=output["dino"], dinohand=output["dinohand"], fused=fused,
                        video=ids, truth=y, time=times, fold=folds, actions=np.asarray(actions),
                        content_cluster=clusters, primary=primary)
    report = {"spec_sha256": spec_hash, "weight_effective": effective, "excluded_videos": excluded_ids,
              "excluded_windows": int((~primary).sum()), "scopes": {}}
    for name, keep in (("primary_excluding_confirmed_duplicates", primary), ("all_training_diagnostic", np.ones(len(y), bool))):
        report["scopes"][name] = {
            "windows": int(keep.sum()), "videos": len(np.unique(ids[keep])), "content_groups": len(np.unique(clusters[keep])),
            "v3": score(y[keep], rgb[keep], ids[keep], folds[keep], actions),
            "fusion_058": score(y[keep], fused[keep], ids[keep], folds[keep], actions),
            "video_cluster_statistics": cluster_statistics(y[keep], rgb[keep].argmax(1), fused[keep].argmax(1), ids[keep], len(actions)),
            "content_cluster_statistics": cluster_statistics(y[keep], rgb[keep].argmax(1), fused[keep].argmax(1), clusters[keep], len(actions))}
    with (OUT / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    for name, row in report["scopes"].items():
        print(name, row["windows"], {arm: (row[arm]["accuracy"], row[arm]["macro_recall"]) for arm in ("v3", "fusion_058")},
              row["video_cluster_statistics"], flush=True)


if __name__ == "__main__":
    main()
