"""Strict leave-source-out 3-fold OOF post-processing calibration for MS-TCN++.

Protocol (no leakage):
1. Reconstruct the exact 3-fold leave-source-out split (FOLDS=3, SEED=20261102)
   and load the served v3+DINOv2 baseline OOF probabilities (output/dinov2-20261102/model/oof.npz).
2. Train 3-fold OOF MS-TCN++ models ONLY for the selected architecture config
   from output/mstcn2-dino-hand-rgb-20261126/config.json (layers=6, stages=1, hidden=128, dropout=0.5),
   caching OOF probabilities to output/mstcn2-dino-hand-rgb-20261126/oof_mstcn2.npz.
3. Grid-search post-processing parameters on OOF training videos mapped to experiment protocols:
     - smoothing_windows in (1, 3, 5)
     - min_conf in (0.30, 0.35, 0.40, 0.45, 0.50)
     - min_segment in (1.0, 1.5, 2.0)
     - blend in (0.50, 0.35) (primary selection on selected blend=0.50; 0.35 recorded for comparison)
   Selection rule (declared before touching held-out videos):
     - Feasible: OOF false <= baseline_oof_false + 2 OR OOF true_when_detected >= 0.88
     - Objective: maximize OOF step_agreement; tie-break by smallest mean_score_gap,
       then fewest false detections, then fewest changed knobs from legacy.
4. Persist selection to output/mstcn2-dino-hand-rgb-20261126/postprocess_selection.json
   BEFORE evaluating any held-out videos.
5. Load the already-trained 5-seed MS-TCN++ ensemble (member-{0..4}.safetensors) without retraining,
   and compare on the independent holdout set:
     (a) Served baseline v3+DINOv2 + legacy post-processing
     (b) MS-TCN++ blend + legacy post-processing (uncalibrated)
     (c) MS-TCN++ blend + CV-calibrated post-processing
   Plus redox BV1xa1hYHE6C diagnostics and step recovery diffs, saved to
   output/mstcn2-dino-hand-rgb-20261126/postprocess_report.json.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import cv_postprocess as cv
import evaluate_universal_steps as steps
import predict_universal_video as served
import train_temporal_segmentation as temporal
import train_universal_semantic_model as semantic
from experiment_evaluation import _PROTOCOLS, MIN_EVIDENCE_SECONDS, build_protocol, evaluate_experiment
from lab_operation_image_probe import load_backbone
from mstcn2_model import FrameFeatureStore

MODEL_DIR_DEFAULT = ROOT / "output/mstcn2-dino-hand-rgb-20261126"
OOF_BASE_DEFAULT = ROOT / "output/dinov2-20261102/model/oof.npz"
DINO_FEATURES_DEFAULT = ROOT / "output/dinov2-20261102/features"
SPLIT_CSV_DEFAULT = ROOT / "output/dataset-audit-20261102-claude/split.csv"

LEGACY_PARAMS = cv.PostParams(
    smoothing_windows=5,
    background_bias=0.0,
    minimum_confidence=0.50,
    minimum_segment_seconds=2.0,
)

SMOOTHING_GRID = (1, 3, 5)
MIN_CONF_GRID = (0.30, 0.35, 0.40, 0.45, 0.50)
MIN_SEGMENT_GRID = (1.0, 1.5, 2.0)
BLEND_GRID = (0.50, 0.35)

MAX_FALSE_DELTA = 2
MIN_TRUE_WHEN_DETECTED = 0.88
REDOX_VIDEO_ID = "BV1xa1hYHE6C"


def load_train_frames_map(split_csv: Path) -> dict[str, str]:
    with split_csv.open(encoding="utf-8-sig") as stream:
        return {row["video_id"]: row["frames_dir"] for row in csv.DictReader(stream) if row["split"] == "train"}


def load_or_compute_oof_mstcn2(
    oof_cache: Path,
    train: list[dict],
    config: dict,
    device: torch.device,
    feature_store: FrameFeatureStore,
    base_oof_path: Path,
    force: bool = False,
) -> dict[str, dict]:
    """Compute or load cached 3-fold leave-source-out OOF probabilities for the selected MS-TCN++ config."""
    actions = list(semantic.ACTIONS)
    base_oof_by_video = temporal.load_v3_dino_oof(base_oof_path, train)
    folds = temporal.fold_sources(train, temporal.FOLDS, temporal.SEED)
    fold_by_source = {src: fold_idx for fold_idx, held in enumerate(folds) for src in held}

    if oof_cache.is_file() and not force:
        with np.load(oof_cache, allow_pickle=False) as stored:
            if list(stored["actions"]) != actions:
                raise ValueError("Cached oof_mstcn2.npz actions mismatch")
            vids = stored["video"]
            times = stored["time"]
            truth = stored["truth"]
            fold_arr = stored["fold"]
            seg_all = stored["mstcn2"]
            base_all = stored["base_v3_dino"]
        by_video: dict[str, dict] = {}
        valid = True
        for video in train:
            mask = vids == video["id"]
            if mask.sum() != len(video["labels"]):
                valid = False
                break
            if not np.allclose(times[mask], video["times"]) or not np.array_equal(truth[mask], video["labels"]):
                valid = False
                break
            by_video[video["id"]] = {
                "fold": int(fold_arr[mask][0]),
                "mstcn2": seg_all[mask].astype(np.float32),
                "base_v3_dino": base_all[mask].astype(np.float32),
            }
        if valid:
            print(f"[OOF] Loaded cached MS-TCN++ 3-fold OOF from {oof_cache}", flush=True)
            return by_video
        print(f"[OOF] Cache {oof_cache} out of date; recomputing 3-fold OOF...", flush=True)

    classes = len(actions)
    arch = config["arch"]
    model_cfg = {
        "hidden": int(config["hidden"]),
        "layers": int(config["layers"]),
        "stages": int(config["stages"]),
        "dropout": float(config["dropout"]),
    }

    by_video = {}
    t0 = time.monotonic()
    for fold_idx, held in enumerate(folds):
        fold_t0 = time.monotonic()
        inner = [video for video in train if video["source"] not in held]
        outer = [video for video in train if video["source"] in held]
        member = temporal.fit_segmenter(
            inner,
            classes,
            model_cfg,
            device,
            temporal.SEED + fold_idx,
            arch=arch,
            feature_store=feature_store,
        )
        for video in outer:
            frames = temporal.window_frames(video["times"], len(video["rgb"]))
            seg_p = temporal.segment_probabilities([member], video["rgb"], device, feature_store=feature_store)[frames]
            by_video[video["id"]] = {
                "fold": fold_idx,
                "mstcn2": seg_p.astype(np.float32),
                "base_v3_dino": base_oof_by_video[video["id"]].astype(np.float32),
            }
        print(
            f"[OOF] Fold {fold_idx}/{temporal.FOLDS - 1} done in {time.monotonic() - fold_t0:.1f}s "
            f"(inner={len(inner)}, outer={len(outer)})",
            flush=True,
        )

    # Save aligned flat arrays in train video order for clean reuse
    vid_list, time_list, truth_list, fold_list, seg_list, base_list = [], [], [], [], [], []
    for video in train:
        n = len(video["labels"])
        rec = by_video[video["id"]]
        vid_list.append(np.full(n, video["id"], dtype=object))
        time_list.append(video["times"].astype(np.float32))
        truth_list.append(video["labels"].astype(np.int64))
        fold_list.append(np.full(n, fold_by_source[video["source"]], dtype=np.int64))
        seg_list.append(rec["mstcn2"])
        base_list.append(rec["base_v3_dino"])

    np.savez_compressed(
        oof_cache,
        actions=np.asarray(actions),
        video=np.concatenate(vid_list).astype(str),
        time=np.concatenate(time_list),
        truth=np.concatenate(truth_list),
        fold=np.concatenate(fold_list),
        mstcn2=np.concatenate(seg_list, axis=0),
        base_v3_dino=np.concatenate(base_list, axis=0),
    )
    print(f"[OOF] Saved 3-fold OOF cache to {oof_cache} ({time.monotonic() - t0:.1f}s total)", flush=True)
    return by_video


def evaluate_oof_video_steps(
    video: dict,
    probabilities: np.ndarray,
    experiment: str,
    allowed: list[str],
    params: cv.PostParams,
    actions: list[str],
) -> dict:
    """Evaluate a single OOF training video at step & score level using served recognize() logic."""
    protocol = build_protocol(experiment)
    with cv.served_constants(params):
        observations = served.recognize(probabilities, video["times"], actions, allowed)
    evaluation = evaluate_experiment(protocol, observations, {"name": "universal"})
    stride = cv.stride_of(video["times"])
    rows, truth_earned, assessed = [], 0, 0
    for step in evaluation["steps"]:
        if not step["acceptedLabels"]:
            continue
        indices = [actions.index(label) for label in step["acceptedLabels"]]
        seconds = float(np.isin(video["labels"], indices).sum()) * stride
        present = seconds >= MIN_EVIDENCE_SECONDS
        detected = bool(step["score"])
        truth_earned += step["maxScore"] if present else 0
        assessed += step["maxScore"]
        rows.append({"step": step["name"], "truth": present, "detected": detected})
    return {
        "video": video["id"],
        "experiment": experiment,
        "steps": rows,
        "auto_score": evaluation["overallScore"],
        "note": evaluation["scoringNote"],
        "label_score": round(truth_earned / assessed * 100) if assessed else None,
    }


def evaluate_oof_combo(
    mapped_videos: list[dict],
    oof_by_video: dict[str, dict],
    blend: float,
    params: cv.PostParams,
    actions: list[str],
) -> dict:
    results = []
    per_fold: dict[int, list[int]] = {}
    for item in mapped_videos:
        video = item["video"]
        rec = oof_by_video[video["id"]]
        p = blend * rec["mstcn2"] + (1.0 - blend) * rec["base_v3_dino"]
        res = evaluate_oof_video_steps(video, p, item["experiment"], item["allowed"], params, actions)
        results.append(res)
        fold_id = rec["fold"]
        agg = per_fold.setdefault(fold_id, [0, 0, 0, 0])
        for row in res["steps"]:
            agg[0] += int(row["truth"] == row["detected"])
            agg[1] += 1
            agg[2] += int(row["truth"] and not row["detected"])
            agg[3] += int(row["detected"] and not row["truth"])
    summary = steps.summarize(results)
    return {
        "blend": blend,
        "params": params.as_dict(),
        **summary,
        "per_fold_agree": {str(k): f"{v[0]}/{v[1]} (miss={v[2]}, false={v[3]})" for k, v in sorted(per_fold.items())},
    }


def select_best_trial(trials: list[dict], baseline_false: int) -> tuple[dict, bool, int]:
    """Select best post-processing parameters under false <= baseline_false + 2 OR true_when_detected >= 0.88."""
    feasible = [
        t for t in trials
        if t["false"] <= baseline_false + MAX_FALSE_DELTA or t["true_when_detected"] >= MIN_TRUE_WHEN_DETECTED
    ]
    pool = feasible if feasible else trials

    def rank_key(t: dict) -> tuple:
        p = cv.PostParams(**t["params"])
        gap = t["mean_score_gap"] if t["mean_score_gap"] is not None else 1e9
        return (
            round(float(t["step_agreement"]), 9),
            -round(float(gap), 9),
            -int(t["false"]),
            -p.changed_from(LEGACY_PARAMS),
        )

    best = max(pool, key=rank_key)
    return best, bool(feasible), len(feasible)


def load_mstcn2_members(
    model_dir: Path,
    config: dict,
    device: torch.device,
) -> list[tuple[torch.nn.Module, np.ndarray, np.ndarray]]:
    """Load already-trained 5-seed MS-TCN++ safetensors + normalization stats without retraining."""
    actions = config["actions"]
    arch = config["arch"]
    members = []
    for path in sorted(model_dir.glob("member-*.safetensors")):
        norm_path = path.with_name(f"{path.stem}-normalization.npz")
        with np.load(norm_path, allow_pickle=False) as stored:
            mean = stored["mean"].astype(np.float32)
            std = stored["std"].astype(np.float32)
        state = load_file(str(path))
        model = temporal.build_segmenter(len(mean), len(actions), config, arch=arch).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()
        members.append((model, mean, std))
    if not members:
        raise FileNotFoundError(f"No MS-TCN++ member safetensors found in {model_dir}")
    return members


def evaluate_holdout_setting(
    predict: Callable[[dict], np.ndarray],
    annotated_tests: list[dict],
    pendulum_tests: list[dict],
    params: cv.PostParams,
    device: torch.device,
) -> dict:
    """Evaluate a predictor + post-processing parameters on the independent holdout set."""
    with cv.served_constants(params):
        result = temporal.evaluate_tests(predict, annotated_tests, pendulum_tests, device)

    # Also compute served-smoothed page accuracy & redox BV1xa1hYHE6C diagnostics
    actions = semantic.ACTIONS
    redox_video = next((v for v in annotated_tests if v["id"] == REDOX_VIDEO_ID), None)
    redox_diag = None
    if redox_video is not None:
        raw_p = predict(redox_video)
        allowed = temporal.allowed_for(steps.EXPERIMENT_BY_VIDEO[REDOX_VIDEO_ID])
        page_p_unsmoothed = served.restrict(raw_p, actions, allowed)
        stride = cv.stride_of(redox_video["times"])
        smooth_w = cv.windows_for_stride(params.smoothing_windows, stride)
        page_p_smoothed = cv.smooth_windows(page_p_unsmoothed, smooth_w)

        y = redox_video["labels"]
        pred_unsmoothed = page_p_unsmoothed.argmax(1)
        pred_smoothed = page_p_smoothed.argmax(1)
        idx_drip = actions.index("drip_titrate")
        idx_pour = actions.index("pour_transfer")

        def _redox_stats(pred: np.ndarray) -> dict:
            drip_mask = y == idx_drip
            non_pour_mask = y != idx_pour
            err_mask = pred != y
            return {
                "windows": int(len(y)),
                "page_accuracy": float((pred == y).mean()),
                "page_macro_recall": cv.macro_recall(y, pred),
                "pour_predicted_count": int((pred == idx_pour).sum()),
                "pour_predicted_ratio": float((pred == idx_pour).mean()),
                "pour_false_positive_count": int(((pred == idx_pour) & non_pour_mask).sum()),
                "pour_false_positive_share_of_errors": float(
                    ((pred == idx_pour) & err_mask).sum() / max(1, err_mask.sum())
                ),
                "drip_windows": int(drip_mask.sum()),
                "drip_recall": float((pred[drip_mask] == idx_drip).mean()) if drip_mask.any() else None,
                "drip_as_pour_count": int((pred[drip_mask] == idx_pour).sum()) if drip_mask.any() else 0,
                "drip_as_pour_ratio": float((pred[drip_mask] == idx_pour).mean()) if drip_mask.any() else None,
            }

        redox_step_row = next((r for r in result["step_results"] if r["video"] == REDOX_VIDEO_ID), None)
        redox_diag = {
            "video": REDOX_VIDEO_ID,
            "smoothing_windows_served": params.smoothing_windows,
            "smoothing_windows_at_video_stride": smooth_w,
            "unsmoothed_page": _redox_stats(pred_unsmoothed),
            "smoothed_page": _redox_stats(pred_smoothed),
            "step_result": redox_step_row,
        }

    return {
        "params": params.as_dict(),
        "pendulum": result["pendulum"],
        "pendulum_excluding_suspect_sources": result["pendulum_excluding_suspect_sources"],
        "other": result["other"],
        "other_excluding_background": result["other_excluding_background"],
        "other_restricted_to_experiment": result["other_restricted_to_experiment"],
        "steps": result["steps"],
        "redox_BV1xa1hYHE6C": redox_diag,
        "step_results": result["step_results"],
    }


def diff_step_results(before: list[dict], after: list[dict]) -> dict:
    """Compare step-by-step outcomes between two holdout evaluations."""
    before_map = {
        (v["video"], v["experiment"], s["step"]): (bool(s["truth"]), bool(s["detected"]))
        for v in before
        for s in v["steps"]
    }
    after_map = {
        (v["video"], v["experiment"], s["step"]): (bool(s["truth"]), bool(s["detected"]))
        for v in after
        for s in v["steps"]
    }
    recovered_miss_to_hit = []
    regressed_hit_to_miss = []
    added_false = []
    removed_false = []
    for key in sorted(before_map):
        truth, det_b = before_map[key]
        _, det_a = after_map[key]
        if det_b == det_a:
            continue
        item = {"video": key[0], "experiment": key[1], "step": key[2], "truth": truth}
        if truth and not det_b and det_a:
            recovered_miss_to_hit.append(item)
        elif truth and det_b and not det_a:
            regressed_hit_to_miss.append(item)
        elif not truth and not det_b and det_a:
            added_false.append(item)
        elif not truth and det_b and not det_a:
            removed_false.append(item)
    return {
        "recovered_miss_to_hit": recovered_miss_to_hit,
        "regressed_hit_to_miss": regressed_hit_to_miss,
        "added_false": added_false,
        "removed_false": removed_false,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR_DEFAULT)
    parser.add_argument("--oof-base", type=Path, default=OOF_BASE_DEFAULT)
    parser.add_argument("--dino-features", type=Path, default=DINO_FEATURES_DEFAULT)
    parser.add_argument("--split-csv", type=Path, default=SPLIT_CSV_DEFAULT)
    parser.add_argument("--force-oof", action="store_true", help="Recompute 3-fold OOF even if cache exists")
    args = parser.parse_args()

    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device: {device} | Model dir: {args.model_dir}", flush=True)

    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    primary_blend = float(config["blend"])
    actions = list(semantic.ACTIONS)
    if config["actions"] != actions:
        raise ValueError("Model config actions do not match semantic.ACTIONS")

    # Load videos & feature store
    backbone = load_backbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone
    train = annotated_train + pendulum_train
    if {v["source"] for v in train} & {v["source"] for v in annotated_tests + pendulum_tests}:
        raise ValueError("Held-out video sources appear in training")

    feature_store = FrameFeatureStore(config["feature_set"], args.dino_features).register(
        train + annotated_tests + pendulum_tests,
        require_dino_path=True,
    )

    # 1. 3-fold OOF MS-TCN++ (cached)
    oof_cache = args.model_dir / "oof_mstcn2.npz"
    oof_by_video = load_or_compute_oof_mstcn2(
        oof_cache=oof_cache,
        train=train,
        config=config,
        device=device,
        feature_store=feature_store,
        base_oof_path=args.oof_base,
        force=args.force_oof,
    )

    # Sanity-check OOF window metrics against selection.json
    y_all = np.concatenate([v["labels"] for v in train])
    p_base_all = np.concatenate([oof_by_video[v["id"]]["base_v3_dino"] for v in train], axis=0)
    p_seg_all = np.concatenate([oof_by_video[v["id"]]["mstcn2"] for v in train], axis=0)
    oof_window_check = {}
    for b in (0.0, 0.35, primary_blend):
        pred = (b * p_seg_all + (1.0 - b) * p_base_all).argmax(1)
        oof_window_check[f"blend_{b:.2f}"] = {
            "accuracy": float((pred == y_all).mean()),
            "macro_recall": temporal.macro_recall(y_all, pred),
        }
    print(f"[OOF] Window check: {json.dumps(oof_window_check)}", flush=True)

    # 2. Map OOF training videos to experiment protocols
    frames_map = load_train_frames_map(args.split_csv)
    protocols = set(_PROTOCOLS)
    mapped_videos = []
    unmapped_ids = []
    for video in train:
        exp = cv.experiment_for(video["id"], frames_map.get(video["id"], ""), protocols)
        if exp:
            mapped_videos.append({
                "video": video,
                "experiment": exp,
                "allowed": temporal.allowed_for(exp),
            })
        else:
            unmapped_ids.append(video["id"])
    print(f"[OOF] Protocol-mapped training videos: {len(mapped_videos)}/{len(train)} (unmapped={len(unmapped_ids)})", flush=True)

    # 3. Baseline OOF step evaluation (v3+DINOv2 + legacy postprocess)
    oof_baseline_legacy = evaluate_oof_combo(mapped_videos, oof_by_video, 0.0, LEGACY_PARAMS, actions)
    oof_mstcn2_legacy = evaluate_oof_combo(mapped_videos, oof_by_video, primary_blend, LEGACY_PARAMS, actions)
    print(
        f"[OOF] Baseline (v3+DINOv2, legacy): agree={oof_baseline_legacy['step_agreement']:.4f} "
        f"(hit={oof_baseline_legacy['hit']}, miss={oof_baseline_legacy['miss']}, "
        f"false={oof_baseline_legacy['false']}, reject={oof_baseline_legacy['reject']}, "
        f"twd={oof_baseline_legacy['true_when_detected']:.4f}, gap={oof_baseline_legacy['mean_score_gap']:.2f})",
        flush=True,
    )
    print(
        f"[OOF] MS-TCN++ (blend={primary_blend:.2f}, legacy): agree={oof_mstcn2_legacy['step_agreement']:.4f} "
        f"(hit={oof_mstcn2_legacy['hit']}, miss={oof_mstcn2_legacy['miss']}, "
        f"false={oof_mstcn2_legacy['false']}, reject={oof_mstcn2_legacy['reject']}, "
        f"twd={oof_mstcn2_legacy['true_when_detected']:.4f}, gap={oof_mstcn2_legacy['mean_score_gap']:.2f})",
        flush=True,
    )

    # 4. Grid search on OOF ONLY
    grid_params = [
        cv.PostParams(smoothing_windows=sw, background_bias=0.0, minimum_confidence=mc, minimum_segment_seconds=ms)
        for sw, mc, ms in itertools.product(SMOOTHING_GRID, MIN_CONF_GRID, MIN_SEGMENT_GRID)
    ]
    trials_by_blend: dict[str, list[dict]] = {}
    selected_by_blend: dict[str, dict] = {}
    for blend in BLEND_GRID:
        blend_key = f"{blend:.2f}"
        blend_trials = [
            evaluate_oof_combo(mapped_videos, oof_by_video, blend, params, actions)
            for params in grid_params
        ]
        best, satisfied, feasible_count = select_best_trial(blend_trials, oof_baseline_legacy["false"])
        trials_by_blend[blend_key] = blend_trials
        selected_by_blend[blend_key] = {
            "selected": best,
            "constraint_satisfied": satisfied,
            "feasible_count": feasible_count,
            "total_trials": len(blend_trials),
            "top5": sorted(
                blend_trials,
                key=lambda t: (
                    round(float(t["step_agreement"]), 9),
                    -round(float(t["mean_score_gap"] if t["mean_score_gap"] is not None else 1e9), 9),
                    -int(t["false"]),
                ),
                reverse=True,
            )[:5],
        }
        print(
            f"[OOF] Selected blend={blend_key}: params={best['params']} | "
            f"agree={best['step_agreement']:.4f} (hit={best['hit']}, miss={best['miss']}, "
            f"false={best['false']}, reject={best['reject']}, twd={best['true_when_detected']:.4f}, "
            f"gap={best['mean_score_gap']:.2f}) | feasible={feasible_count}/{len(blend_trials)}",
            flush=True,
        )

    primary_key = f"{primary_blend:.2f}"
    primary_selected = selected_by_blend[primary_key]["selected"]

    # Persist selection BEFORE touching held-out videos
    selection_payload = {
        "protocol": {
            "folds": temporal.FOLDS,
            "seed": temporal.SEED,
            "base_oof": str(args.oof_base.relative_to(ROOT)),
            "mstcn2_oof_cache": str(oof_cache.relative_to(ROOT)),
            "mapped_train_videos": len(mapped_videos),
            "total_train_videos": len(train),
            "unmapped_train_videos": unmapped_ids,
            "rule": (
                f"Feasible: OOF false <= baseline_false + {MAX_FALSE_DELTA} "
                f"OR OOF true_when_detected >= {MIN_TRUE_WHEN_DETECTED}. "
                "Maximize OOF step_agreement; tie-break by smallest mean_score_gap, "
                "then fewest false detections, then fewest changed knobs from legacy."
            ),
            "grid": {
                "smoothing_windows": list(SMOOTHING_GRID),
                "min_conf": list(MIN_CONF_GRID),
                "min_segment": list(MIN_SEGMENT_GRID),
                "blend": list(BLEND_GRID),
            },
        },
        "oof_window_check": oof_window_check,
        "oof_baseline_v3_dino_legacy": oof_baseline_legacy,
        "oof_mstcn2_legacy": oof_mstcn2_legacy,
        "primary_blend": primary_blend,
        "selected": primary_selected,
        "selected_by_blend": selected_by_blend,
        "trials_by_blend": trials_by_blend,
    }
    selection_payload["sha256"] = cv.selection_hash({
        "primary_blend": primary_blend,
        "selected_params": primary_selected["params"],
        "oof_baseline_false": oof_baseline_legacy["false"],
    })
    selection_path = args.model_dir / "postprocess_selection.json"
    selection_path.write_text(json.dumps(selection_payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[SELECT] Wrote {selection_path} (sha256={selection_payload['sha256'][:12]}...)", flush=True)

    # 5. Load trained 5-seed MS-TCN++ ensemble (no retraining) and evaluate on independent holdout set
    head_members, _ = served.load_members(served.MODEL_DIR, device)
    base_predictor = temporal.make_v3_dino_baseline(head_members, feature_store, device)
    mstcn2_members = load_mstcn2_members(args.model_dir, config, device)
    print(f"[HOLDOUT] Loaded {len(mstcn2_members)} trained MS-TCN++ members from {args.model_dir}", flush=True)

    seg_frame_cache: dict[int, np.ndarray] = {}

    def get_seg_frames(rgb: np.ndarray) -> np.ndarray:
        key = id(rgb)
        if key not in seg_frame_cache:
            seg_frame_cache[key] = temporal.segment_probabilities(
                mstcn2_members, rgb, device, feature_store=feature_store
            )
        return seg_frame_cache[key]

    def make_blend_predictor(blend_weight: float) -> Callable[[dict], np.ndarray]:
        def predict(video: dict) -> np.ndarray:
            frames = temporal.window_frames(video["times"], len(video["rgb"]))
            seg_p = get_seg_frames(video["rgb"])[frames]
            return blend_weight * seg_p + (1.0 - blend_weight) * base_predictor(video)
        return predict

    pred_blend_primary = make_blend_predictor(primary_blend)
    selected_params_primary = cv.PostParams(**primary_selected["params"])

    eval_a = evaluate_holdout_setting(base_predictor, annotated_tests, pendulum_tests, LEGACY_PARAMS, device)
    eval_b = evaluate_holdout_setting(pred_blend_primary, annotated_tests, pendulum_tests, LEGACY_PARAMS, device)
    eval_c = evaluate_holdout_setting(pred_blend_primary, annotated_tests, pendulum_tests, selected_params_primary, device)

    # Supplementary: blend=0.35 with its CV-calibrated post-processing
    secondary_blend = 0.35
    selected_params_secondary = cv.PostParams(**selected_by_blend[f"{secondary_blend:.2f}"]["selected"]["params"])
    eval_d = evaluate_holdout_setting(
        make_blend_predictor(secondary_blend),
        annotated_tests,
        pendulum_tests,
        selected_params_secondary,
        device,
    )

    diff_b_to_c = diff_step_results(eval_b["step_results"], eval_c["step_results"])
    diff_a_to_c = diff_step_results(eval_a["step_results"], eval_c["step_results"])

    report = {
        "model_dir": str(args.model_dir.relative_to(ROOT)),
        "selection_sha256": selection_payload["sha256"],
        "members_loaded": len(mstcn2_members),
        "primary_blend": primary_blend,
        "selected_params": selected_params_primary.as_dict(),
        "oof_summary": {
            "baseline_v3_dino_legacy": oof_baseline_legacy,
            "mstcn2_legacy": oof_mstcn2_legacy,
            "mstcn2_cv_calibrated": primary_selected,
            "mstcn2_blend035_cv_calibrated": selected_by_blend["0.35"]["selected"],
        },
        "holdout": {
            "a_baseline_v3_dino_legacy": eval_a,
            "b_mstcn2_legacy": eval_b,
            "c_mstcn2_cv_calibrated": eval_c,
            "d_mstcn2_blend035_cv_calibrated": eval_d,
        },
        "step_diffs": {
            "mstcn2_legacy_to_cv_calibrated": diff_b_to_c,
            "baseline_legacy_to_mstcn2_cv_calibrated": diff_a_to_c,
        },
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }

    report_path = args.model_dir / "postprocess_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[REPORT] Wrote {report_path} in {report['elapsed_seconds']}s", flush=True)

    # Concise stdout summary
    print("\n=== HOLDOUT STEP SUMMARY ===", flush=True)
    for label, ev in (
        ("(a) Baseline v3+DINOv2 + legacy", eval_a),
        ("(b) MS-TCN++ (0.50) + legacy", eval_b),
        ("(c) MS-TCN++ (0.50) + CV-cal", eval_c),
        ("(d) MS-TCN++ (0.35) + CV-cal", eval_d),
    ):
        st = ev["steps"]
        rx = ev["redox_BV1xa1hYHE6C"]["smoothed_page"]
        print(
            f"{label:32s} | agree={st['step_agreement']*100:5.2f}% "
            f"(hit={st['hit']:2d} miss={st['miss']:2d} false={st['false']:2d} rej={st['reject']:2d}) "
            f"twd={st['true_when_detected']*100:5.2f}% gap={st['mean_score_gap']:5.2f} "
            f"| redox_page={rx['page_accuracy']*100:5.2f}% drip->pour={rx['drip_as_pour_ratio']*100:5.2f}%",
            flush=True,
        )
    print("\nRecovered miss->hit (b -> c):", diff_b_to_c["recovered_miss_to_hit"], flush=True)
    print("Regressed hit->miss (b -> c):", diff_b_to_c["regressed_hit_to_miss"], flush=True)
    print("Added false (b -> c):", diff_b_to_c["added_false"], flush=True)
    print("Removed false (b -> c):", diff_b_to_c["removed_false"], flush=True)


if __name__ == "__main__":
    main()
