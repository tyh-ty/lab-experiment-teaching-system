"""Zero-retrain 4-way diagnostic of adjust_instrument vs wire_connect confusion.

Evaluates the candidate 5-seed window heads and 5-seed MS-TCN++ on real electricity
dev/holdout videos (Suite A: BV1do4y1f7vu + Suite B: 2 holdout videos in
electricity-public-20261126-merged.json) and the 13 real train videos as a sanity check.

Strictly does NOT load, evaluate, or tune on blind-test-20261127-electricity.json.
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

DEFAULT_HEADS_DIR = ROOT / "output/electricity-real13-b3d400-joint-strat65/heads"
DEFAULT_MSTCN2_DIR = ROOT / "output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035"
DEFAULT_MERGED_ANNOTATIONS = ROOT / "ml/annotations/electricity-public-20261126-merged.json"
DEFAULT_MERGED_FEATURES = ROOT / "output/electricity-public-20261126-merged/features"
DEFAULT_SUITE_A_ANNOTATIONS = ROOT / "ml/annotations/public-videos-20261031.json"
DEFAULT_OUTPUT = ROOT / "output/electricity-real13-b3d400-joint-strat65/diagnose_adjust_vs_wire.json"

SUITE_A_REL_KEY = "electricity/BV1do4y1f7vu"
SUITE_A_ID = "BV1do4y1f7vu"
BLIND_TEST_SENTINEL = "blind-test-20261127-electricity"

BLEND_WEIGHTS: tuple[float, ...] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
STAY_BONUSES: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
ORDER_PENALTIES: tuple[float, ...] = (0.5, 1.0, 2.0)
DURATION_BUCKETS: tuple[str, ...] = ("<3s", "3-8s", ">8s")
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


def assert_not_blind_test(*paths: Path) -> None:
    for p in paths:
        if BLIND_TEST_SENTINEL in str(p).replace("\\", "/"):
            raise ValueError(f"Refusing to access blind-test path: {p}")


def load_suite_a_video(annotations_path: Path, device: Any) -> dict[str, Any]:
    """Load Suite A (BV1do4y1f7vu) with stride=1 from frozen RGB cache (no backbone needed)."""
    import train_universal_electricity_round as round_data

    semantic = round_data.semantic
    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    if SUITE_A_REL_KEY not in ann["videos"]:
        raise KeyError(f"Missing {SUITE_A_REL_KEY} in {annotations_path}")
    segments = ann["videos"][SUITE_A_REL_KEY]
    frames_dir = ROOT / ann["root"] / SUITE_A_REL_KEY / "frames_5fps"
    with round_data.strict_rgb_cache(semantic.CACHE):
        video = semantic.segment_video(SUITE_A_ID, SUITE_A_ID, frames_dir, segments, None, device, stride=1)
    video["experiment"] = "electricity"
    video["raw_segments"] = [(float(s), float(e), str(lbl)) for s, e, lbl in segments]
    video["split"] = "suite_a"
    return video


def load_merged_electricity_videos(
    annotations_path: Path,
    features_dir: Path,
    device: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train13 and Suite B holdout videos with stride=1 strictly from pre-extracted features."""
    import train_universal_electricity_round as round_data

    semantic = round_data.semantic
    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    root_rel = ann["root"]
    holdout_raw = set(ann.get("holdout", []))
    holdout_ids = {Path(item).name for item in holdout_raw}
    sources_map = ann.get("sources", {})

    train_videos: list[dict[str, Any]] = []
    holdout_videos: list[dict[str, Any]] = []
    with round_data.strict_rgb_cache(features_dir / "rgb"):
        for rel_key, segments in ann["videos"].items():
            vid = Path(rel_key).name
            is_holdout = rel_key in holdout_raw or vid in holdout_ids
            frames_dir = ROOT / root_rel / rel_key / "frames_5fps"
            source = sources_map.get(rel_key, sources_map.get(vid, vid))
            video = semantic.segment_video(vid, source, frames_dir, segments, None, device, stride=1)
            video["experiment"] = "electricity"
            video["raw_segments"] = [(float(s), float(e), str(lbl)) for s, e, lbl in segments]
            video["split"] = "suite_b" if is_holdout else "train13"
            if not len(video["labels"]):
                raise ValueError(f"{vid}: 0 labeled windows")
            (holdout_videos if is_holdout else train_videos).append(video)
    return train_videos, holdout_videos


def evaluate_decoded_split(
    videos: Sequence[dict[str, Any]],
    probs_by_vid: dict[str, np.ndarray],
    pred_times_by_vid: dict[str, np.ndarray],
    *,
    actions: Sequence[str],
    decode_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any], list[str]], tuple[list[dict[str, Any]], np.ndarray]],
    protocol: dict[str, Any],
    allowed: list[str],
) -> dict[str, Any]:
    """Evaluate a probability map + decoder on a list of videos."""
    import eval_blind_test_electricity as blind_eval
    import temporal_viterbi_eval as tve

    records: list[dict[str, Any]] = []
    all_gt: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    per_video: dict[str, dict[str, Any]] = {}

    idx_adj = actions.index("adjust_instrument")
    idx_wire = actions.index("wire_connect")

    for video in videos:
        vid = video["id"]
        gt_labels = np.asarray(video["labels"], dtype=np.int64)
        gt_times = np.asarray(video["times"], dtype=np.float64)
        gt_segs = tve.labels_to_segments(gt_labels, gt_times, actions)

        pred_times = pred_times_by_vid[vid]
        probs = probs_by_vid[vid]
        pred_segs, pred_states = decode_fn(probs, pred_times, protocol, allowed)

        rec = tve._evaluate_single_video_record(
            vid, "electricity", protocol, gt_labels, gt_times, gt_segs, pred_segs, pred_states, pred_times,
        )
        records.append(rec)

        aligned_pred = tve.align_predictions_to_times(pred_states, pred_times, gt_times)
        all_gt.append(gt_labels)
        all_pred.append(aligned_pred)

        vid_cls = blind_eval.compute_confusion_and_class_metrics(gt_labels, aligned_pred, actions, ELECTRICITY_CLASSES)
        adj_to_wire_v = int(((gt_labels == idx_adj) & (aligned_pred == idx_wire)).sum())
        wire_to_adj_v = int(((gt_labels == idx_wire) & (aligned_pred == idx_adj)).sum())
        per_video[vid] = {
            "window_acc": float(rec["window_acc"]),
            "f1@0.25": float(rec["f1"][0.25]["f1"]),
            "f1@0.50": float(rec["f1"][0.50]["f1"]),
            "edit_score": float(rec["edit_score"]),
            "adjust_instrument": vid_cls["per_action"]["adjust_instrument"],
            "wire_connect": vid_cls["per_action"]["wire_connect"],
            "adjust_to_wire": adj_to_wire_v,
            "wire_to_adjust": wire_to_adj_v,
        }

    agg = tve.aggregate_video_evaluations(records, tve.DEFAULT_THRESHOLDS)
    y_cat = np.concatenate(all_gt) if all_gt else np.zeros(0, dtype=np.int64)
    p_cat = np.concatenate(all_pred) if all_pred else np.zeros(0, dtype=np.int64)
    cls_metrics = blind_eval.compute_confusion_and_class_metrics(y_cat, p_cat, actions, ELECTRICITY_CLASSES)

    adj_to_wire = int(((y_cat == idx_adj) & (p_cat == idx_wire)).sum())
    wire_to_adjust = int(((y_cat == idx_wire) & (p_cat == idx_adj)).sum())

    return {
        "videos": int(agg["videos"]),
        "window_acc": float(agg["window_acc"]),
        "macro_f1": float(cls_metrics["macro_f1"]),
        "f1@0.25": float(agg["f1_micro"]["f1@0.25"]["f1"]),
        "f1@0.50": float(agg["f1_micro"]["f1@0.50"]["f1"]),
        "edit_score": float(agg["edit_score"]),
        "adjust_instrument": {
            k: cls_metrics["per_action"]["adjust_instrument"][k]
            for k in ("support", "pred_windows", "precision", "recall", "f1")
        },
        "wire_connect": {
            k: cls_metrics["per_action"]["wire_connect"][k]
            for k in ("support", "pred_windows", "precision", "recall", "f1")
        },
        "adjust_to_wire": adj_to_wire,
        "wire_to_adjust": wire_to_adjust,
        "per_video": per_video,
    }


def summarize_margins(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p25": None,
            "p75": None,
            "frac_gt_0": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "frac_gt_0": float(np.mean(arr > 0.0)),
    }


def duration_bucket(duration_s: float) -> str:
    if duration_s < 3.0:
        return "<3s"
    if duration_s <= 8.0:
        return "3-8s"
    return ">8s"


def analyze_margins_and_segments(
    videos: Sequence[dict[str, Any]],
    probs_by_vid: dict[str, np.ndarray],
    pred_times_by_vid: dict[str, np.ndarray],
    *,
    actions: Sequence[str],
    decode_threshold: Callable[[np.ndarray, np.ndarray, dict[str, Any], list[str]], tuple[list[dict[str, Any]], np.ndarray]],
    protocol: dict[str, Any],
    allowed: list[str],
) -> dict[str, Any]:
    """Compute log-prob margin stats and adjust_instrument segment hit/miss breakdowns on 0.5s grid."""
    import temporal_viterbi_eval as tve

    idx_adj = actions.index("adjust_instrument")
    idx_wire = actions.index("wire_connect")

    adj_interior: list[float] = []
    adj_boundary: list[float] = []
    wire_interior: list[float] = []

    bucket_acc: dict[str, dict[str, Any]] = {
        b: {
            "segments": 0,
            "seg_hit_any": 0,
            "seg_hit_tiou25": 0,
            "windows": 0,
            "win_hit_adjust": 0,
            "win_miss_wire": 0,
            "win_miss_other": 0,
            "margins": [],
        }
        for b in DURATION_BUCKETS
    }
    by_video: dict[str, dict[str, Any]] = {}

    for video in videos:
        vid = video["id"]
        pred_times = pred_times_by_vid[vid]
        probs = probs_by_vid[vid]
        pred_segs, pred_states = decode_threshold(probs, pred_times, protocol, allowed)
        pred_adj_segs = [s for s in pred_segs if s["label"] == "adjust_instrument"]

        margins = np.log(np.clip(probs[:, idx_adj], 0.0, 1.0) + 1e-8) - np.log(
            np.clip(probs[:, idx_wire], 0.0, 1.0) + 1e-8
        )

        raw_segments = video["raw_segments"]
        n_segs = len(raw_segments)

        vid_entry: dict[str, Any] = {
            "segments": 0,
            "seg_hit_any": 0,
            "seg_hit_tiou25": 0,
            "windows": 0,
            "win_hit_adjust": 0,
            "win_miss_wire": 0,
            "win_miss_other": 0,
            "adj_interior_margins": [],
            "adj_boundary_margins": [],
            "wire_interior_margins": [],
            "segment_details": [],
        }

        for seg_idx, (seg_start, seg_end, seg_label) in enumerate(raw_segments):
            if seg_idx == n_segs - 1:
                mask = (pred_times >= seg_start) & (pred_times <= seg_end)
            else:
                mask = (pred_times >= seg_start) & (pred_times < seg_end)
            indices = np.flatnonzero(mask)

            if seg_label == "adjust_instrument":
                dur = float(seg_end - seg_start)
                bkt = duration_bucket(dur)
                b = bucket_acc[bkt]
                b["segments"] += 1
                vid_entry["segments"] += 1

                gt_seg_obj = {"label": "adjust_instrument", "start": seg_start, "end": seg_end}
                max_overlap = max((tve.segment_overlap(p, gt_seg_obj) for p in pred_adj_segs), default=0.0)
                max_tiou = max((tve.segment_tiou(p, gt_seg_obj) for p in pred_adj_segs), default=0.0)
                hit_any = max_overlap > 0.0
                hit_tiou25 = max_tiou >= 0.25
                if hit_any:
                    b["seg_hit_any"] += 1
                    vid_entry["seg_hit_any"] += 1
                if hit_tiou25:
                    b["seg_hit_tiou25"] += 1
                    vid_entry["seg_hit_tiou25"] += 1

                seg_win_hit = 0
                seg_win_wire = 0
                seg_win_other = 0
                seg_margins: list[float] = []
                for wi in indices.tolist():
                    t = float(pred_times[wi])
                    m = float(margins[wi])
                    dist = min(t - seg_start, seg_end - t)
                    if dist > 1.0:
                        adj_interior.append(m)
                        vid_entry["adj_interior_margins"].append(m)
                    else:
                        adj_boundary.append(m)
                        vid_entry["adj_boundary_margins"].append(m)
                    seg_margins.append(m)
                    b["margins"].append(m)
                    st = int(pred_states[wi])
                    if st == idx_adj:
                        seg_win_hit += 1
                    elif st == idx_wire:
                        seg_win_wire += 1
                    else:
                        seg_win_other += 1

                n_win = len(indices)
                b["windows"] += n_win
                b["win_hit_adjust"] += seg_win_hit
                b["win_miss_wire"] += seg_win_wire
                b["win_miss_other"] += seg_win_other

                vid_entry["windows"] += n_win
                vid_entry["win_hit_adjust"] += seg_win_hit
                vid_entry["win_miss_wire"] += seg_win_wire
                vid_entry["win_miss_other"] += seg_win_other
                vid_entry["segment_details"].append({
                    "start": round(seg_start, 2),
                    "end": round(seg_end, 2),
                    "duration_s": round(dur, 2),
                    "bucket": bkt,
                    "windows": n_win,
                    "win_hit_adjust": seg_win_hit,
                    "win_miss_wire": seg_win_wire,
                    "win_miss_other": seg_win_other,
                    "hit_any": hit_any,
                    "hit_tiou25": hit_tiou25,
                    "max_tiou": round(float(max_tiou), 4),
                    "mean_margin": float(np.mean(seg_margins)) if seg_margins else None,
                })
            elif seg_label == "wire_connect":
                for wi in indices.tolist():
                    t = float(pred_times[wi])
                    dist = min(t - seg_start, seg_end - t)
                    if dist > 1.0:
                        m = float(margins[wi])
                        wire_interior.append(m)
                        vid_entry["wire_interior_margins"].append(m)

        by_video[vid] = {
            "segments": vid_entry["segments"],
            "seg_hit_any": vid_entry["seg_hit_any"],
            "seg_hit_tiou25": vid_entry["seg_hit_tiou25"],
            "seg_hit_any_rate": (vid_entry["seg_hit_any"] / vid_entry["segments"]) if vid_entry["segments"] else None,
            "seg_hit_tiou25_rate": (vid_entry["seg_hit_tiou25"] / vid_entry["segments"]) if vid_entry["segments"] else None,
            "windows": vid_entry["windows"],
            "win_hit_adjust": vid_entry["win_hit_adjust"],
            "win_miss_wire": vid_entry["win_miss_wire"],
            "win_miss_other": vid_entry["win_miss_other"],
            "win_recall": (vid_entry["win_hit_adjust"] / vid_entry["windows"]) if vid_entry["windows"] else None,
            "win_wire_confusion_rate": (vid_entry["win_miss_wire"] / vid_entry["windows"]) if vid_entry["windows"] else None,
            "margins": {
                "adjust_interior": summarize_margins(vid_entry["adj_interior_margins"]),
                "adjust_boundary": summarize_margins(vid_entry["adj_boundary_margins"]),
                "wire_interior": summarize_margins(vid_entry["wire_interior_margins"]),
            },
            "segment_details": vid_entry["segment_details"],
        }

    by_duration: dict[str, dict[str, Any]] = {}
    for bkt in DURATION_BUCKETS:
        b = bucket_acc[bkt]
        by_duration[bkt] = {
            "segments": b["segments"],
            "seg_hit_any": b["seg_hit_any"],
            "seg_hit_tiou25": b["seg_hit_tiou25"],
            "seg_hit_any_rate": (b["seg_hit_any"] / b["segments"]) if b["segments"] else None,
            "seg_hit_tiou25_rate": (b["seg_hit_tiou25"] / b["segments"]) if b["segments"] else None,
            "windows": b["windows"],
            "win_hit_adjust": b["win_hit_adjust"],
            "win_miss_wire": b["win_miss_wire"],
            "win_miss_other": b["win_miss_other"],
            "win_recall": (b["win_hit_adjust"] / b["windows"]) if b["windows"] else None,
            "win_wire_confusion_rate": (b["win_miss_wire"] / b["windows"]) if b["windows"] else None,
            "margin_summary": summarize_margins(b["margins"]),
        }

    return {
        "margins": {
            "adjust_interior": summarize_margins(adj_interior),
            "adjust_boundary": summarize_margins(adj_boundary),
            "wire_interior": summarize_margins(wire_interior),
        },
        "adjust_by_duration": by_duration,
        "adjust_by_video": by_video,
    }


def format_metrics_row(label: str, m: dict[str, Any]) -> str:
    adj = m["adjust_instrument"]
    wire = m["wire_connect"]
    return (
        f"{label:28} {m['window_acc']:6.2%} {m['macro_f1']:6.2%} "
        f"{adj['precision']:6.2%} {adj['recall']:6.2%} {adj['f1']:6.2%} "
        f"{wire['precision']:6.2%} {wire['recall']:6.2%} {wire['f1']:6.2%} "
        f"{m['f1@0.25']:6.2%} {m['f1@0.50']:6.2%} {m['edit_score']:6.2%} "
        f"{m['adjust_to_wire']:5d} {m['wire_to_adjust']:5d}"
    )


def print_summary(report: dict[str, Any]) -> None:
    hdr = (
        f"{'Config':28} {'WinAcc':>6} {'MacF1':>6} "
        f"{'AdjP':>6} {'AdjR':>6} {'AdjF1':>6} "
        f"{'WireP':>6} {'WireR':>6} {'WireF1':>6} "
        f"{'F1@.25':>6} {'F1@.50':>6} {'Edit':>6} "
        f"{'A->W':>5} {'W->A':>5}"
    )

    print("\n=== 1. BRANCH & BLEND SWEEP (THRESHOLD DECODER) ===", flush=True)
    for split_name in ("dev_all", "suite_a", "suite_b", "train13"):
        print(f"\n[{split_name.upper()}]", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for row in report["branch_sweep"][split_name]:
            w = row["w_mstcn2"]
            tag = f"w={w:.2f}"
            if w == 0.0:
                tag += " (heads_only)"
            elif w == 1.0:
                tag += " (mstcn2_only)"
            print(format_metrics_row(tag, row["metrics"]), flush=True)

    print("\n=== 2. DECODER COMPARISON (THRESHOLD VS VITERBI) ===", flush=True)
    print(f"Best dev_all blend weight: w={report['decoder_comparison']['best_w_mstcn2']:.2f}", flush=True)
    for w_key, split_dict in report["decoder_comparison"]["by_blend"].items():
        for split_name in ("dev_all", "train13"):
            print(f"\n[blend={w_key} | {split_name.upper()}]", flush=True)
            print(hdr, flush=True)
            print("-" * len(hdr), flush=True)
            print(format_metrics_row("threshold", split_dict[split_name]["threshold"]), flush=True)
            for vrow in split_dict[split_name]["viterbi"]:
                tag = f"vit s={vrow['stay_bonus']:.1f} o={vrow['order_penalty']:.1f}"
                print(format_metrics_row(tag, vrow["metrics"]), flush=True)

    print("\n=== 3. LOG-PROB MARGIN ANALYSIS: log(p(adj)+1e-8) - log(p(wire)+1e-8) ===", flush=True)
    mhdr = f"{'Branch / Region':34} {'N':>6} {'Mean':>7} {'Med':>7} {'P25':>7} {'P75':>7} {'Frac>0':>7}"
    for split_name in ("dev_all", "train13"):
        print(f"\n[{split_name.upper()}]", flush=True)
        print(mhdr, flush=True)
        print("-" * len(mhdr), flush=True)
        for branch in ("heads_only", "mstcn2_only", "blend_0.5"):
            margins = report["margin_analysis"][split_name][branch]["margins"]
            for region in ("adjust_interior", "adjust_boundary", "wire_interior"):
                s = margins[region]
                if s["count"] == 0:
                    print(f"{branch + ' / ' + region:34} {0:6d} {'n/a':>7} {'n/a':>7} {'n/a':>7} {'n/a':>7} {'n/a':>7}", flush=True)
                else:
                    print(
                        f"{branch + ' / ' + region:34} {s['count']:6d} {s['mean']:7.3f} {s['median']:7.3f} "
                        f"{s['p25']:7.3f} {s['p75']:7.3f} {s['frac_gt_0']:7.2%}",
                        flush=True,
                    )

        print(f"\n[{split_name.upper()} - adjust_instrument by duration bucket]", flush=True)
        bhdr = f"{'Branch / Bucket':28} {'Segs':>4} {'HitAny':>7} {'Hit25':>7} {'Win':>5} {'AdjHit':>6} {'->Wire':>6} {'->Oth':>6} {'WinRec':>7} {'MeanM':>7}"
        print(bhdr, flush=True)
        print("-" * len(bhdr), flush=True)
        for branch in ("heads_only", "mstcn2_only", "blend_0.5"):
            by_dur = report["margin_analysis"][split_name][branch]["adjust_by_duration"]
            for bkt in DURATION_BUCKETS:
                d = by_dur[bkt]
                ha = f"{d['seg_hit_any_rate']:7.1%}" if d["seg_hit_any_rate"] is not None else f"{'n/a':>7}"
                h25 = f"{d['seg_hit_tiou25_rate']:7.1%}" if d["seg_hit_tiou25_rate"] is not None else f"{'n/a':>7}"
                wr = f"{d['win_recall']:7.1%}" if d["win_recall"] is not None else f"{'n/a':>7}"
                mm = f"{d['margin_summary']['mean']:7.3f}" if d["margin_summary"]["mean"] is not None else f"{'n/a':>7}"
                print(
                    f"{branch + ' / ' + bkt:28} {d['segments']:4d} {ha} {h25} {d['windows']:5d} "
                    f"{d['win_hit_adjust']:6d} {d['win_miss_wire']:6d} {d['win_miss_other']:6d} {wr} {mm}",
                    flush=True,
                )

    print("\n[DEV_ALL - adjust_instrument by video (blend_0.5 / heads_only / mstcn2_only)]", flush=True)
    vhdr = f"{'Video / Branch':30} {'Segs':>4} {'Hit25':>6} {'Win':>5} {'AdjHit':>6} {'->Wire':>6} {'WinRec':>7} {'AdjIntM':>8}"
    print(vhdr, flush=True)
    print("-" * len(vhdr), flush=True)
    dev_vids = list(report["margin_analysis"]["dev_all"]["blend_0.5"]["adjust_by_video"].keys())
    for vid in dev_vids:
        for branch in ("heads_only", "mstcn2_only", "blend_0.5"):
            v = report["margin_analysis"]["dev_all"][branch]["adjust_by_video"][vid]
            wr = f"{v['win_recall']:7.1%}" if v["win_recall"] is not None else f"{'n/a':>7}"
            im = v["margins"]["adjust_interior"]["mean"]
            ims = f"{im:8.3f}" if im is not None else f"{'n/a':>8}"
            print(
                f"{vid + ' / ' + branch:30} {v['segments']:4d} {v['seg_hit_tiou25']:3d}/{v['segments']:<2d} "
                f"{v['windows']:5d} {v['win_hit_adjust']:6d} {v['win_miss_wire']:6d} {wr} {ims}",
                flush=True,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads-dir", type=Path, default=DEFAULT_HEADS_DIR)
    parser.add_argument("--mstcn2-dir", type=Path, default=DEFAULT_MSTCN2_DIR)
    parser.add_argument("--merged-annotations", type=Path, default=DEFAULT_MERGED_ANNOTATIONS)
    parser.add_argument("--merged-features", type=Path, default=DEFAULT_MERGED_FEATURES)
    parser.add_argument("--suite-a-annotations", type=Path, default=DEFAULT_SUITE_A_ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    assert_not_blind_test(
        args.merged_annotations,
        args.merged_features,
        args.suite_a_annotations,
        args.output,
    )
    output_path = args.output.resolve()
    if any(output_path.is_relative_to(ROOT / p) for p in ("backend/models", "ml/config")):
        raise ValueError("--output must be outside backend/models and ml/config")

    import torch
    import eval_electricity_b3d100_joint as joint_eval
    import predict_universal_video as served
    import run_electricity_b3d100_mstcn2 as mstcn
    import temporal_viterbi_eval as tve
    import train_universal_electricity_round as round_data
    from experiment_evaluation import build_protocol
    from mstcn2_model import FrameFeatureStore

    semantic = round_data.semantic
    started = time.monotonic()
    torch.set_num_threads(4)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    # 1. Load datasets (strictly dev/holdout + train13; never blind test)
    suite_a = [load_suite_a_video(args.suite_a_annotations, device)]
    train13, suite_b = load_merged_electricity_videos(args.merged_annotations, args.merged_features, device)
    dev_all = suite_a + suite_b
    all_videos = dev_all + train13
    print(
        f"[DATA] device={device} suite_a={len(suite_a)} suite_b={len(suite_b)} "
        f"dev_all={len(dev_all)} train13={len(train13)}",
        flush=True,
    )

    # 2. Load candidate 5-seed window heads and 5-seed MS-TCN++
    candidate_cfg = joint_eval.load_mstcn2_config(args.mstcn2_dir)
    joint_eval.check_head_files(args.heads_dir)

    inputs = round_data.DinoInputs()
    inputs.add_many(suite_a, round_data.FROZEN_DINO_FEATURES)
    inputs.add_many(suite_b + train13, args.merged_features / "dino")

    store = FrameFeatureStore(candidate_cfg["feature_set"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_a, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_b + train13, args.merged_features / "dino")

    new_rgb, new_actions = round_data.load_members(args.heads_dir / "universal-v3", device)
    if new_actions != semantic.ACTIONS:
        raise ValueError("Candidate window head action vocabulary mismatch")
    new_dino = {
        arm: round_data.load_arm(args.heads_dir / "dino-candidate", arm, device)
        for arm in ("dino", "dinohand")
    }
    predict_heads = round_data.make_before_predictors(new_rgb, new_dino, inputs, device)["before_deployed_blend"]
    predict_mstcn2 = joint_eval.make_tcn_predictor(args.mstcn2_dir, candidate_cfg, store, device)

    # 3. Precompute raw probabilities on the exact 0.5s serving window grid for all videos
    pred_times_by_vid: dict[str, np.ndarray] = {}
    p_heads_by_vid: dict[str, np.ndarray] = {}
    p_mstcn2_by_vid: dict[str, np.ndarray] = {}
    for video in all_videos:
        vid = video["id"]
        pt = served.window_times(len(video["rgb"]))
        if not len(pt):
            raise ValueError(f"{vid}: no serving windows")
        pred_times_by_vid[vid] = pt
        v_grid = {**video, "times": pt}
        p_heads_by_vid[vid] = np.asarray(predict_heads(v_grid), dtype=np.float64)
        p_mstcn2_by_vid[vid] = np.asarray(predict_mstcn2(v_grid), dtype=np.float64)
    print(f"[INFER] computed heads & mstcn2 probs for {len(all_videos)} videos in {time.monotonic() - started:.1f}s", flush=True)

    protocol = build_protocol("electricity")
    allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})
    decoders = joint_eval.make_decoders()
    decode_threshold = decoders["threshold"]

    splits: dict[str, list[dict[str, Any]]] = {
        "dev_all": dev_all,
        "suite_a": suite_a,
        "suite_b": suite_b,
        "train13": train13,
    }

    def blended_probs(w: float) -> dict[str, np.ndarray]:
        return {
            vid: (1.0 - w) * p_heads_by_vid[vid] + w * p_mstcn2_by_vid[vid]
            for vid in pred_times_by_vid
        }

    # Diagnostic 1: Branch comparison + blend sweep (threshold decoding)
    branch_sweep: dict[str, list[dict[str, Any]]] = {k: [] for k in splits}
    for w in BLEND_WEIGHTS:
        probs_w = blended_probs(w)
        for split_name, vids in splits.items():
            metrics = evaluate_decoded_split(
                vids,
                probs_w,
                pred_times_by_vid,
                actions=semantic.ACTIONS,
                decode_fn=decode_threshold,
                protocol=protocol,
                allowed=allowed,
            )
            branch_sweep[split_name].append({"w_mstcn2": float(w), "metrics": metrics})

    # Select best blend weight on dev_all (by adjust_instrument F1, then macro_f1, f1@0.25, window_acc)
    best_row = max(
        branch_sweep["dev_all"],
        key=lambda r: (
            r["metrics"]["adjust_instrument"]["f1"],
            r["metrics"]["macro_f1"],
            r["metrics"]["f1@0.25"],
            r["metrics"]["window_acc"],
        ),
    )
    best_w = float(best_row["w_mstcn2"])
    decoder_weights = [best_w] if best_w == 0.5 else [best_w, 0.5]

    # Diagnostic 2: Decoder comparison (threshold vs Viterbi grid)
    base_viterbi_params = dict(served.VITERBI_GATED_PARAMS)
    decoder_by_blend: dict[str, dict[str, Any]] = {}
    for w in decoder_weights:
        w_key = f"{w:.2f}"
        probs_w = blended_probs(w)
        decoder_by_blend[w_key] = {}
        for split_name, vids in splits.items():
            thr_metrics = evaluate_decoded_split(
                vids,
                probs_w,
                pred_times_by_vid,
                actions=semantic.ACTIONS,
                decode_fn=decode_threshold,
                protocol=protocol,
                allowed=allowed,
            )
            viterbi_rows: list[dict[str, Any]] = []
            for stay_bonus in STAY_BONUSES:
                for order_penalty in ORDER_PENALTIES:
                    vparams = {
                        **base_viterbi_params,
                        "stay_bonus": float(stay_bonus),
                        "order_penalty": float(order_penalty),
                    }

                    def decode_vit(
                        probs: np.ndarray,
                        times: np.ndarray,
                        proto: dict[str, Any],
                        _allowed: list[str],
                        _vp: dict[str, float] = vparams,
                    ) -> tuple[list[dict[str, Any]], np.ndarray]:
                        return tve.viterbi_protocol_decode(
                            probs, times, semantic.ACTIONS, proto, return_states=True, **_vp,
                        )

                    v_metrics = evaluate_decoded_split(
                        vids,
                        probs_w,
                        pred_times_by_vid,
                        actions=semantic.ACTIONS,
                        decode_fn=decode_vit,
                        protocol=protocol,
                        allowed=allowed,
                    )
                    viterbi_rows.append({
                        "stay_bonus": float(stay_bonus),
                        "order_penalty": float(order_penalty),
                        "metrics": v_metrics,
                    })
            decoder_by_blend[w_key][split_name] = {
                "threshold": thr_metrics,
                "viterbi": viterbi_rows,
            }

    # Diagnostic 3: Log-prob margin analysis & segment hit/miss breakdowns
    margin_branches = {
        "heads_only": p_heads_by_vid,
        "mstcn2_only": p_mstcn2_by_vid,
        "blend_0.5": blended_probs(0.5),
    }
    margin_analysis: dict[str, dict[str, Any]] = {}
    for split_name, vids in splits.items():
        margin_analysis[split_name] = {
            branch_name: analyze_margins_and_segments(
                vids,
                branch_probs,
                pred_times_by_vid,
                actions=semantic.ACTIONS,
                decode_threshold=decode_threshold,
                protocol=protocol,
                allowed=allowed,
            )
            for branch_name, branch_probs in margin_branches.items()
        }

    report = {
        "schema_version": 1,
        "models": {
            "heads_dir": str(args.heads_dir.resolve()),
            "mstcn2_dir": str(args.mstcn2_dir.resolve()),
        },
        "datasets": {
            "suite_a": [v["id"] for v in suite_a],
            "suite_b": [v["id"] for v in suite_b],
            "dev_all": [v["id"] for v in dev_all],
            "train13": [v["id"] for v in train13],
        },
        "decoders": {
            "threshold": served.MSTCN2_POSTPROCESS_DEFAULTS.as_dict(),
            "viterbi_base": base_viterbi_params,
            "viterbi_grid": {
                "stay_bonus": list(STAY_BONUSES),
                "order_penalty": list(ORDER_PENALTIES),
            },
        },
        "branch_sweep": branch_sweep,
        "decoder_comparison": {
            "best_w_mstcn2": best_w,
            "selection_criterion": "dev_all (adjust_instrument.f1, macro_f1, f1@0.25, window_acc)",
            "evaluated_weights": decoder_weights,
            "by_blend": decoder_by_blend,
        },
        "margin_analysis": margin_analysis,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }

    write_json_atomic(output_path, report)
    print_summary(report)
    print(f"\n[REPORT] saved to {output_path} ({report['elapsed_seconds']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
