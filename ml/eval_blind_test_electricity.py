"""Blind-test per-action evaluation for electricity action recognition models.

Compares three systems on the same blind-test videos using pre-extracted features
(`boxes`, `rgb`, `dino`) and ground-truth timeline annotations:
  (a) before_deployed_mstcn2
      backend/models/universal-v3-dino058 + backend/models/mstcn2-dino-hand-rgb (threshold)
  (b) real13_b3d400_joint_threshold
      output/electricity-real13-b3d400-joint-strat65/heads +
      output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035 (threshold)
  (c) real13_b3d400_joint_viterbi
      same joint model with protocol-order-constrained gated Viterbi decoding

Strictly read-only with respect to backend/models/, ml/config/, and existing model weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

DEFAULT_ANNOTATIONS = ROOT / "ml/annotations/blind-test-20261127-electricity.json"
DEFAULT_DATASET_DIR = ROOT / "datasets/blind-test-20261127-electricity"
DEFAULT_FEATURES_DIR = ROOT / "output/blind-test-20261127-electricity/features"
DEFAULT_REPORT_PATH = ROOT / "output/blind-test-20261127-electricity/blind_report.json"

DEFAULT_DEPLOYED_HEADS_DIR = ROOT / "backend/models/universal-v3-dino058"
DEFAULT_DEPLOYED_MSTCN2_DIR = ROOT / "backend/models/mstcn2-dino-hand-rgb"
DEFAULT_CANDIDATE_HEADS_DIR = ROOT / "output/electricity-real13-b3d400-joint-strat65/heads"
DEFAULT_CANDIDATE_MSTCN2_DIR = ROOT / "output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035"

JOINT_BLEND = 0.50
SEEDS = 5
ELECTRICITY_CLASSES: tuple[str, ...] = (
    "wire_connect",
    "adjust_instrument",
    "read_instrument",
    "write_record",
    "handle_equipment",
    "background",
)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_confusion_and_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    actions: Sequence[str],
    target_classes: Sequence[str] = ELECTRICITY_CLASSES,
) -> dict[str, Any]:
    """Compute per-class Support/Precision/Recall/F1, Macro-Recall/F1, and KxK confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.shape != y_p.shape:
        raise ValueError(f"y_true shape {y_t.shape} != y_pred shape {y_p.shape}")

    action_to_idx = {name: idx for idx, name in enumerate(actions)}
    class_indices = [action_to_idx[name] for name in target_classes]
    k = len(target_classes)
    matrix = np.zeros((k, k), dtype=np.int64)

    pos_by_action_idx = {act_idx: pos for pos, act_idx in enumerate(class_indices)}
    other_true = 0
    other_pred = 0
    for t_val, p_val in zip(y_t.tolist(), y_p.tolist(), strict=True):
        ti = pos_by_action_idx.get(t_val)
        pi = pos_by_action_idx.get(p_val)
        if ti is not None and pi is not None:
            matrix[ti, pi] += 1
        else:
            if ti is None:
                other_true += 1
            if pi is None:
                other_pred += 1

    per_action: dict[str, dict[str, Any]] = {}
    recalls_present: list[float] = []
    f1s_present: list[float] = []
    recalls_all: list[float] = []
    f1s_all: list[float] = []

    for pos, name in enumerate(target_classes):
        act_idx = class_indices[pos]
        tp = int(((y_t == act_idx) & (y_p == act_idx)).sum())
        fp = int(((y_t != act_idx) & (y_p == act_idx)).sum())
        fn = int(((y_t == act_idx) & (y_p != act_idx)).sum())
        support = tp + fn
        pred_count = tp + fp
        precision = (tp / pred_count) if pred_count > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        per_action[name] = {
            "support": int(support),
            "pred_windows": int(pred_count),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        recalls_all.append(float(recall))
        f1s_all.append(float(f1))
        if support > 0:
            recalls_present.append(float(recall))
            f1s_present.append(float(f1))

    return {
        "classes": list(target_classes),
        "per_action": per_action,
        "macro_recall": float(np.mean(recalls_present)) if recalls_present else 0.0,
        "macro_f1": float(np.mean(f1s_present)) if f1s_present else 0.0,
        "macro_recall_all6": float(np.mean(recalls_all)) if recalls_all else 0.0,
        "macro_f1_all6": float(np.mean(f1s_all)) if f1s_all else 0.0,
        "present_classes": len(recalls_present),
        "confusion_matrix": {
            "labels": list(target_classes),
            "matrix": matrix.tolist(),
            "outside_target_true": int(other_true),
            "outside_target_pred": int(other_pred),
        },
    }


def load_blind_test_videos(
    annotations_path: Path,
    features_dir: Path,
    device: Any,
    default_dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> list[dict[str, Any]]:
    """Load all blind-test videos with stride=1 strictly from pre-extracted features."""
    import train_universal_electricity_round as round_data

    semantic = round_data.semantic
    if not annotations_path.is_file():
        raise FileNotFoundError(f"Missing annotations file: {annotations_path}")

    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    root_rel = ann.get("root")
    dataset_root = (ROOT / root_rel) if root_rel else default_dataset_dir
    sources_map = ann.get("sources", {})
    videos_map = ann.get("videos", {})
    if not isinstance(videos_map, dict) or not videos_map:
        raise ValueError(f"{annotations_path}: expected non-empty 'videos' mapping")

    videos: list[dict[str, Any]] = []
    with round_data.strict_rgb_cache(features_dir / "rgb"):
        for rel_key, segments in videos_map.items():
            vid = Path(rel_key).name
            frames_dir = dataset_root / rel_key / "frames_5fps"
            if not frames_dir.is_dir():
                frames_dir = dataset_root / vid / "frames_5fps"
            if not frames_dir.is_dir():
                raise FileNotFoundError(f"Missing frames_5fps for {vid}: {frames_dir}")
            dino_file = features_dir / "dino" / f"{vid}.npz"
            if not dino_file.is_file():
                raise FileNotFoundError(f"Missing DINO features for {vid}: {dino_file}")
            source = sources_map.get(rel_key, sources_map.get(vid, vid))
            video = semantic.segment_video(vid, source, frames_dir, segments, None, device, stride=1)
            video["experiment"] = "electricity"
            if not len(video["labels"]):
                raise ValueError(f"{vid}: 0 labeled windows produced from {annotations_path}")
            videos.append(video)
    return videos


def evaluate_model_on_blind_test(
    model_name: str,
    videos: Sequence[dict[str, Any]],
    *,
    actions: Sequence[str],
    predict_probs: Callable[[dict[str, Any]], np.ndarray],
    decode_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any], list[str]], tuple[list[dict[str, Any]], np.ndarray]],
    protocol: dict[str, Any],
    allowed: list[str],
) -> dict[str, Any]:
    """Evaluate one model + decoder on all blind-test videos."""
    import predict_universal_video as served
    import temporal_viterbi_eval as tve

    records: list[dict[str, Any]] = []
    per_video_rows: list[dict[str, Any]] = []
    all_gt_labels: list[np.ndarray] = []
    all_pred_states: list[np.ndarray] = []

    for video in videos:
        vid = video["id"]
        gt_labels = np.asarray(video["labels"], dtype=np.int64)
        gt_times = np.asarray(video["times"], dtype=np.float64)
        gt_segs = tve.labels_to_segments(gt_labels, gt_times, actions)

        pred_times = served.window_times(len(video["rgb"]))
        if not len(pred_times):
            raise ValueError(f"{vid}: no serving windows")
        probs = predict_probs({**video, "times": pred_times})
        pred_segs, pred_states = decode_fn(probs, pred_times, protocol, allowed)

        rec = tve._evaluate_single_video_record(
            vid,
            "electricity",
            protocol,
            gt_labels,
            gt_times,
            gt_segs,
            pred_segs,
            pred_states,
            pred_times,
        )
        records.append(rec)

        aligned_pred = tve.align_predictions_to_times(pred_states, pred_times, gt_times)
        all_gt_labels.append(gt_labels)
        all_pred_states.append(aligned_pred)

        vid_cls = compute_confusion_and_class_metrics(gt_labels, aligned_pred, actions, ELECTRICITY_CLASSES)
        per_action_recall = {
            cls_name: (
                vid_cls["per_action"][cls_name]["recall"]
                if vid_cls["per_action"][cls_name]["support"] > 0
                else None
            )
            for cls_name in ELECTRICITY_CLASSES
        }
        per_video_rows.append({
            "video": vid,
            "window_acc": float(rec["window_acc"]),
            "window_correct": int(rec["window_correct"]),
            "window_total": int(rec["window_total"]),
            "f1@0.10": float(rec["f1"][0.10]["f1"]),
            "f1@0.25": float(rec["f1"][0.25]["f1"]),
            "f1@0.50": float(rec["f1"][0.50]["f1"]),
            "edit_score": float(rec["edit_score"]),
            "grounded_step_agreement": float(rec["step_metrics"]["grounded"]["agreement"]),
            "per_action_recall": per_action_recall,
            "per_action_support": {
                cls_name: int(vid_cls["per_action"][cls_name]["support"])
                for cls_name in ELECTRICITY_CLASSES
            },
            "pred_segment_count": int(rec["pred_segment_count"]),
            "gt_segment_count": int(rec["gt_segment_count"]),
        })

    agg = tve.aggregate_video_evaluations(records, tve.DEFAULT_THRESHOLDS)
    y_cat = np.concatenate(all_gt_labels) if all_gt_labels else np.zeros(0, dtype=np.int64)
    p_cat = np.concatenate(all_pred_states) if all_pred_states else np.zeros(0, dtype=np.int64)
    cls_metrics = compute_confusion_and_class_metrics(y_cat, p_cat, actions, ELECTRICITY_CLASSES)

    overall = {
        "videos": int(agg["videos"]),
        "window_acc": float(agg["window_acc"]),
        "window_correct": int(agg["window_correct"]),
        "window_total": int(agg["window_total"]),
        "macro_recall": float(cls_metrics["macro_recall"]),
        "macro_f1": float(cls_metrics["macro_f1"]),
        "macro_recall_all6": float(cls_metrics["macro_recall_all6"]),
        "macro_f1_all6": float(cls_metrics["macro_f1_all6"]),
        "f1@0.10": float(agg["f1_micro"]["f1@0.10"]["f1"]),
        "f1@0.25": float(agg["f1_micro"]["f1@0.25"]["f1"]),
        "f1@0.50": float(agg["f1_micro"]["f1@0.50"]["f1"]),
        "f1_micro": agg["f1_micro"],
        "f1_macro": agg["f1_macro"],
        "edit_score": float(agg["edit_score"]),
        "grounded_step": float(agg["grounded_step"]["agreement"]),
        "grounded_step_details": agg["grounded_step"],
        "legacy_step_details": agg["legacy_step"],
        "total_steps": int(agg["total_steps"]),
    }

    return {
        "model": model_name,
        "overall": overall,
        "per_action": cls_metrics["per_action"],
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "per_video": per_video_rows,
    }


def print_report(results: dict[str, dict[str, Any]]) -> None:
    print("\n=== OVERALL BLIND TEST METRICS ===", flush=True)
    header = (
        f"{'Model':34} {'WinAcc':>7} {'MacRec':>7} {'MacF1':>7} "
        f"{'F1@.10':>7} {'F1@.25':>7} {'F1@.50':>7} {'Edit':>7} {'GrdStep':>8}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, res in results.items():
        ov = res["overall"]
        print(
            f"{name:34} {ov['window_acc']:7.2%} {ov['macro_recall']:7.2%} {ov['macro_f1']:7.2%} "
            f"{ov['f1@0.10']:7.2%} {ov['f1@0.25']:7.2%} {ov['f1@0.50']:7.2%} "
            f"{ov['edit_score']:7.2%} {ov['grounded_step']:8.2%}",
            flush=True,
        )

    for name, res in results.items():
        print(f"\n=== PER-ACTION BREAKDOWN: {name} ===", flush=True)
        print(f"{'Action':20} {'Support':>8} {'Pred':>8} {'Prec':>8} {'Recall':>8} {'F1':>8}", flush=True)
        for cls_name in ELECTRICITY_CLASSES:
            row = res["per_action"][cls_name]
            print(
                f"{cls_name:20} {row['support']:8d} {row['pred_windows']:8d} "
                f"{row['precision']:8.2%} {row['recall']:8.2%} {row['f1']:8.2%}",
                flush=True,
            )

        cm = res["confusion_matrix"]
        labels = cm["labels"]
        mat = cm["matrix"]
        short = [lbl[:8] for lbl in labels]
        print(f"\n6x6 Confusion Matrix (rows=GT, cols=Pred): {name}", flush=True)
        print(f"{'GT/Pred':18} " + " ".join(f"{s:>8}" for s in short), flush=True)
        for lbl, row_vals in zip(labels, mat, strict=True):
            print(f"{lbl:18} " + " ".join(f"{v:8d}" for v in row_vals), flush=True)

        print(f"\n=== PER-VIDEO BREAKDOWN: {name} ===", flush=True)
        print(
            f"{'Video':15} {'WinAcc':>7} {'F1@.25':>7} {'F1@.50':>7} "
            f"{'WireR':>7} {'AdjR':>7} {'ReadR':>7} {'WritR':>7} {'HandR':>7} {'BgR':>7}",
            flush=True,
        )
        for vrow in res["per_video"]:
            recs = [vrow["per_action_recall"][c] for c in ELECTRICITY_CLASSES]
            rec_str = " ".join(f"{r:7.2%}" if r is not None else f"{'n/a':>7}" for r in recs)
            print(
                f"{vrow['video']:15} {vrow['window_acc']:7.2%} {vrow['f1@0.25']:7.2%} {vrow['f1@0.50']:7.2%} {rec_str}",
                flush=True,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--deployed-heads", type=Path, default=DEFAULT_DEPLOYED_HEADS_DIR)
    parser.add_argument("--deployed-mstcn2", type=Path, default=DEFAULT_DEPLOYED_MSTCN2_DIR)
    parser.add_argument("--candidate-heads", type=Path, default=DEFAULT_CANDIDATE_HEADS_DIR)
    parser.add_argument("--candidate-mstcn2", type=Path, default=DEFAULT_CANDIDATE_MSTCN2_DIR)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_path = args.output.resolve()
    if any(output_path.is_relative_to(ROOT / p) for p in ("backend/models", "ml/config")):
        raise ValueError("--output must be outside backend/models and ml/config")

    import torch
    import eval_electricity_b3d100_joint as joint_eval
    import predict_universal_video as served
    import run_electricity_b3d100_mstcn2 as mstcn
    import train_universal_electricity_round as round_data
    from experiment_evaluation import build_protocol
    from mstcn2_model import FrameFeatureStore

    semantic = round_data.semantic
    seg = round_data.seg

    started = time.monotonic()
    torch.set_num_threads(4)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    videos = load_blind_test_videos(args.annotations, args.features, device)
    print(f"[DATA] loaded {len(videos)} blind-test videos on {device}", flush=True)

    deployed_cfg = joint_eval.load_mstcn2_config(args.deployed_mstcn2)
    candidate_cfg = joint_eval.load_mstcn2_config(args.candidate_mstcn2)
    joint_eval.check_head_files(args.deployed_heads)
    joint_eval.check_head_files(args.candidate_heads)

    inputs = round_data.DinoInputs()
    dino_dir = args.features / "dino"
    inputs.add_many(videos, dino_dir)
    store = FrameFeatureStore(candidate_cfg["feature_set"], dino_dir)
    mstcn.register_videos_with_dino_dir(store, videos, dino_dir)

    # (a) Deployed baseline: backend/models/universal-v3-dino058 + backend/models/mstcn2-dino-hand-rgb
    old_rgb, old_actions = round_data.load_members(args.deployed_heads / "universal-v3", device)
    if old_actions != semantic.ACTIONS:
        raise ValueError("Deployed window head action vocabulary mismatch")
    old_heads = seg.make_v3_dino_baseline(old_rgb, store, device, dino_dir=args.deployed_heads / "dino-candidate")
    old_tcn = joint_eval.make_tcn_predictor(args.deployed_mstcn2, deployed_cfg, store, device)
    deployed_blend = float(served.DEFAULT_MSTCN2_BLEND_WEIGHT)
    predict_before = lambda video: deployed_blend * old_tcn(video) + (1.0 - deployed_blend) * old_heads(video)

    # (b) & (c) Candidate 13-real + 400-sim joint model
    new_rgb, new_actions = round_data.load_members(args.candidate_heads / "universal-v3", device)
    if new_actions != semantic.ACTIONS:
        raise ValueError("Candidate window head action vocabulary mismatch")
    new_dino = {
        arm: round_data.load_arm(args.candidate_heads / "dino-candidate", arm, device)
        for arm in ("dino", "dinohand")
    }
    new_heads = round_data.make_before_predictors(new_rgb, new_dino, inputs, device)["before_deployed_blend"]
    new_tcn = joint_eval.make_tcn_predictor(args.candidate_mstcn2, candidate_cfg, store, device)
    predict_joint = lambda video: JOINT_BLEND * new_tcn(video) + (1.0 - JOINT_BLEND) * new_heads(video)

    decoders = joint_eval.make_decoders()
    protocol = build_protocol("electricity")
    allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})

    systems = (
        ("before_deployed_mstcn2", predict_before, decoders["threshold"]),
        ("real13_b3d400_joint_threshold", predict_joint, decoders["threshold"]),
        ("real13_b3d400_joint_viterbi", predict_joint, decoders["viterbi"]),
    )

    results: dict[str, dict[str, Any]] = {}
    for name, predictor, decoder in systems:
        t0 = time.monotonic()
        results[name] = evaluate_model_on_blind_test(
            name,
            videos,
            actions=semantic.ACTIONS,
            predict_probs=predictor,
            decode_fn=decoder,
            protocol=protocol,
            allowed=allowed,
        )
        print(f"[EVAL] finished {name} in {time.monotonic() - t0:.1f}s", flush=True)

    payload = {
        "schema_version": 1,
        "annotations": str(args.annotations.resolve()),
        "features_dir": str(args.features.resolve()),
        "videos": [v["id"] for v in videos],
        "classes": list(ELECTRICITY_CLASSES),
        "models": {
            "before_deployed_mstcn2": {
                "heads": str(args.deployed_heads.resolve()),
                "mstcn2": str(args.deployed_mstcn2.resolve()),
                "blend": deployed_blend,
                "decoder": "threshold",
            },
            "real13_b3d400_joint_threshold": {
                "heads": str(args.candidate_heads.resolve()),
                "mstcn2": str(args.candidate_mstcn2.resolve()),
                "blend": JOINT_BLEND,
                "decoder": "threshold",
            },
            "real13_b3d400_joint_viterbi": {
                "heads": str(args.candidate_heads.resolve()),
                "mstcn2": str(args.candidate_mstcn2.resolve()),
                "blend": JOINT_BLEND,
                "decoder": "viterbi",
            },
        },
        "decoders": {
            "threshold": served.MSTCN2_POSTPROCESS_DEFAULTS.as_dict(),
            "viterbi": served.VITERBI_GATED_PARAMS,
        },
        "results": results,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }

    write_json_atomic(output_path, payload)
    print_report(results)
    print(f"\n[REPORT] saved to {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
