"""Cached zero-retrain 2x2 ablation of window heads x MS-TCN++ temperature on dev_all.

Evaluates:
- 2x2 grid at fixed w_mstcn2 = 0.35, head T = 0.9 sharpening, and Viterbi
  (stay_bonus=2.0, order_penalty=1.0, background_bias=0.5,
   minimum_confidence=0.35, min_segment_seconds=1.0):
    1. Head mixtures:
       - head_current: sharpen(0.42 * p_rgb + 0.29 * p_dino + 0.29 * p_dinohand, T=0.9)
       - head_no_rgb:  sharpen(0.50 * p_dino + 0.50 * p_dinohand, T=0.9)
    2. MS-TCN++ temperature before fusion:
       - tcn_raw (T_tcn = 1.0): unchanged p_tcn
       - tcn_soft15 (T_tcn = 1.5): softmax(log(clip(p_tcn, 1e-8, 1.0)) / 1.5)
- 3 individual-head reference rows with w_mstcn2 = 0.0:
    - rgb_only, dino_only, dinohand_only

Datasets: dev_all = Suite A (BV1do4y1f7vu) + Suite B (BV1dV411j7MN, BV1zL4y1j7oa).
Strictly excludes blind-test-20261127-electricity.json.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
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
DEFAULT_OUTPUT = ROOT / "output/electricity-real13-b3d400-joint-strat65/ablate_heads_tcn_2x2.json"

EXPECTED_DEV_IDS: tuple[str, ...] = ("BV1do4y1f7vu", "BV1dV411j7MN", "BV1zL4y1j7oa")
W_MSTCN2 = 0.35
HEAD_TEMPERATURE = 0.9
TCN_SOFT_TEMPERATURE = 1.5

VITERBI_PARAMS: dict[str, float] = {
    "stay_bonus": 2.0,
    "order_penalty": 1.0,
    "background_bias": 0.5,
    "minimum_confidence": 0.35,
    "min_segment_seconds": 1.0,
}

ELECTRICITY_CLASSES: tuple[str, ...] = (
    "wire_connect",
    "adjust_instrument",
    "read_instrument",
    "write_record",
    "handle_equipment",
    "background",
)


def temper_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply softmax(log(clip(p, 1e-8, 1.0)) / T) row-wise."""
    if temperature == 1.0:
        return np.asarray(probs, dtype=np.float64)
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)) / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def compute_margin_stats(
    videos: Sequence[dict[str, Any]],
    probs_by_vid: dict[str, np.ndarray],
    pred_times_by_vid: dict[str, np.ndarray],
    actions: Sequence[str],
) -> dict[str, Any]:
    """Compute pre-decode margin = log(p(adjust)+1e-8) - log(p(wire)+1e-8) stats."""
    from diagnose_adjust_vs_wire import summarize_margins

    idx_adj = actions.index("adjust_instrument")
    idx_wire = actions.index("wire_connect")

    agg_adj_int: list[float] = []
    agg_adj_bnd: list[float] = []
    agg_wire_int: list[float] = []
    per_video: dict[str, dict[str, Any]] = {}

    for video in videos:
        vid = video["id"]
        pred_times = pred_times_by_vid[vid]
        probs = probs_by_vid[vid]
        margins = np.log(np.clip(probs[:, idx_adj], 0.0, 1.0) + 1e-8) - np.log(
            np.clip(probs[:, idx_wire], 0.0, 1.0) + 1e-8
        )

        v_adj_int: list[float] = []
        v_adj_bnd: list[float] = []
        v_wire_int: list[float] = []

        raw_segments = video["raw_segments"]
        n_segs = len(raw_segments)
        for seg_idx, (seg_start, seg_end, seg_label) in enumerate(raw_segments):
            if seg_idx == n_segs - 1:
                mask = (pred_times >= seg_start) & (pred_times <= seg_end)
            else:
                mask = (pred_times >= seg_start) & (pred_times < seg_end)
            indices = np.flatnonzero(mask)
            if seg_label == "adjust_instrument":
                for wi in indices.tolist():
                    t = float(pred_times[wi])
                    m = float(margins[wi])
                    if min(t - seg_start, seg_end - t) > 1.0:
                        v_adj_int.append(m)
                        agg_adj_int.append(m)
                    else:
                        v_adj_bnd.append(m)
                        agg_adj_bnd.append(m)
            elif seg_label == "wire_connect":
                for wi in indices.tolist():
                    t = float(pred_times[wi])
                    if min(t - seg_start, seg_end - t) > 1.0:
                        m = float(margins[wi])
                        v_wire_int.append(m)
                        agg_wire_int.append(m)

        per_video[vid] = {
            "adjust_interior": summarize_margins(v_adj_int),
            "adjust_boundary": summarize_margins(v_adj_bnd),
            "wire_interior": summarize_margins(v_wire_int),
        }

    return {
        "aggregate": {
            "adjust_interior": summarize_margins(agg_adj_int),
            "adjust_boundary": summarize_margins(agg_adj_bnd),
            "wire_interior": summarize_margins(agg_wire_int),
        },
        "per_video": per_video,
    }


def evaluate_split_full(
    videos: Sequence[dict[str, Any]],
    probs_by_vid: dict[str, np.ndarray],
    pred_times_by_vid: dict[str, np.ndarray],
    *,
    actions: Sequence[str],
    decode_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any], list[str]], tuple[list[dict[str, Any]], np.ndarray]],
    protocol: dict[str, Any],
    allowed: list[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate decoded metrics on a split, including per-video Macro-F1, and return aligned preds."""
    import eval_blind_test_electricity as blind_eval
    import temporal_viterbi_eval as tve

    records: list[dict[str, Any]] = []
    all_gt: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    per_video: dict[str, dict[str, Any]] = {}
    aligned_by_vid: dict[str, np.ndarray] = {}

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
        aligned_by_vid[vid] = aligned_pred
        all_gt.append(gt_labels)
        all_pred.append(aligned_pred)

        vid_cls = blind_eval.compute_confusion_and_class_metrics(gt_labels, aligned_pred, actions, ELECTRICITY_CLASSES)
        adj_to_wire_v = int(((gt_labels == idx_adj) & (aligned_pred == idx_wire)).sum())
        wire_to_adj_v = int(((gt_labels == idx_wire) & (aligned_pred == idx_adj)).sum())
        per_video[vid] = {
            "window_acc": float(rec["window_acc"]),
            "macro_f1": float(vid_cls["macro_f1"]),
            "f1@0.25": float(rec["f1"][0.25]["f1"]),
            "f1@0.50": float(rec["f1"][0.50]["f1"]),
            "edit_score": float(rec["edit_score"]),
            "adjust_instrument": {
                k: vid_cls["per_action"]["adjust_instrument"][k]
                for k in ("support", "pred_windows", "precision", "recall", "f1")
            },
            "wire_connect": {
                k: vid_cls["per_action"]["wire_connect"][k]
                for k in ("support", "pred_windows", "precision", "recall", "f1")
            },
            "adjust_to_wire": adj_to_wire_v,
            "wire_to_adjust": wire_to_adj_v,
        }

    agg = tve.aggregate_video_evaluations(records, tve.DEFAULT_THRESHOLDS)
    y_cat = np.concatenate(all_gt) if all_gt else np.zeros(0, dtype=np.int64)
    p_cat = np.concatenate(all_pred) if all_pred else np.zeros(0, dtype=np.int64)
    cls_metrics = blind_eval.compute_confusion_and_class_metrics(y_cat, p_cat, actions, ELECTRICITY_CLASSES)

    adj_to_wire = int(((y_cat == idx_adj) & (p_cat == idx_wire)).sum())
    wire_to_adjust = int(((y_cat == idx_wire) & (p_cat == idx_adj)).sum())

    metrics = {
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
    return metrics, aligned_by_vid


def _prev_next_non_bg(raw_segments: Sequence[tuple[float, float, str]], idx: int) -> tuple[str, str]:
    prev_lbl = "START"
    for j in range(idx - 1, -1, -1):
        if raw_segments[j][2] != "background":
            prev_lbl = raw_segments[j][2]
            break
    next_lbl = "END"
    for j in range(idx + 1, len(raw_segments)):
        if raw_segments[j][2] != "background":
            next_lbl = raw_segments[j][2]
            break
    return prev_lbl, next_lbl


def _classify_transition(prev_lbl: str, next_lbl: str) -> str:
    if prev_lbl == "wire_connect" and next_lbl == "read_instrument":
        return "standard_wire_adj_read"
    if prev_lbl == "wire_connect" and next_lbl == "wire_connect":
        return "wire_adj_wire"
    return "other_atypical"


def compute_failure_mode_breakdown(
    videos: Sequence[dict[str, Any]],
    aligned_by_vid: dict[str, np.ndarray],
    actions: Sequence[str],
) -> dict[str, Any]:
    """Break down all adjust->wire errors by interior/boundary and transition context."""
    idx_adj = actions.index("adjust_instrument")
    idx_wire = actions.index("wire_connect")

    total_adj_windows = 0
    total_a2w_errors = 0

    region_gt = Counter({"adjust_interior": 0, "adjust_boundary": 0})
    region_err = Counter({"adjust_interior": 0, "adjust_boundary": 0})

    trans_gt = Counter({"standard_wire_adj_read": 0, "wire_adj_wire": 0, "other_atypical": 0})
    trans_err = Counter({"standard_wire_adj_read": 0, "wire_adj_wire": 0, "other_atypical": 0})
    exact_trans_gt: Counter[str] = Counter()
    exact_trans_err: Counter[str] = Counter()

    per_video: dict[str, dict[str, Any]] = {}
    segment_rows: list[dict[str, Any]] = []

    for video in videos:
        vid = video["id"]
        gt_labels = np.asarray(video["labels"], dtype=np.int64)
        gt_times = np.asarray(video["times"], dtype=np.float64)
        pred_labels = aligned_by_vid[vid]
        raw_segments = video["raw_segments"]
        n_segs = len(raw_segments)

        # Build metadata for each adjust_instrument segment
        adj_segs: list[dict[str, Any]] = []
        for seg_idx, (seg_start, seg_end, seg_label) in enumerate(raw_segments):
            if seg_label != "adjust_instrument":
                continue
            prev_lbl, next_lbl = _prev_next_non_bg(raw_segments, seg_idx)
            trans_group = _classify_transition(prev_lbl, next_lbl)
            exact_trans = f"{prev_lbl}->adjust_instrument->{next_lbl}"
            adj_segs.append({
                "seg_idx": seg_idx,
                "start": float(seg_start),
                "end": float(seg_end),
                "duration_s": round(float(seg_end - seg_start), 2),
                "prev_non_bg": prev_lbl,
                "next_non_bg": next_lbl,
                "transition_group": trans_group,
                "exact_transition": exact_trans,
                "gt_windows": 0,
                "a2w_errors": 0,
                "a2w_interior": 0,
                "a2w_boundary": 0,
            })

        v_region_err = Counter({"adjust_interior": 0, "adjust_boundary": 0})
        v_trans_err = Counter({"standard_wire_adj_read": 0, "wire_adj_wire": 0, "other_atypical": 0})
        v_total_err = 0
        v_total_gt = 0

        adj_indices = np.flatnonzero(gt_labels == idx_adj)
        for wi in adj_indices.tolist():
            t = float(gt_times[wi])
            is_a2w = int(pred_labels[wi]) == idx_wire

            # Match window timestamp to its raw adjust_instrument segment
            matched = None
            for s in adj_segs:
                if s["seg_idx"] == n_segs - 1:
                    if s["start"] <= t <= s["end"]:
                        matched = s
                        break
                else:
                    if s["start"] <= t < s["end"]:
                        matched = s
                        break
            if matched is None and adj_segs:
                # Fallback to nearest adjust segment if boundary rounding occurs
                matched = min(adj_segs, key=lambda s: min(abs(t - s["start"]), abs(t - s["end"])))

            if matched is None:
                continue

            dist = min(t - matched["start"], matched["end"] - t)
            region = "adjust_interior" if dist > 1.0 else "adjust_boundary"
            tgroup = matched["transition_group"]
            etrans = matched["exact_transition"]

            total_adj_windows += 1
            v_total_gt += 1
            matched["gt_windows"] += 1
            region_gt[region] += 1
            trans_gt[tgroup] += 1
            exact_trans_gt[etrans] += 1

            if is_a2w:
                total_a2w_errors += 1
                v_total_err += 1
                matched["a2w_errors"] += 1
                if region == "adjust_interior":
                    matched["a2w_interior"] += 1
                else:
                    matched["a2w_boundary"] += 1
                region_err[region] += 1
                v_region_err[region] += 1
                trans_err[tgroup] += 1
                v_trans_err[tgroup] += 1
                exact_trans_err[etrans] += 1

        for s in adj_segs:
            segment_rows.append({"video": vid, **s})

        per_video[vid] = {
            "total_adj_windows": v_total_gt,
            "total_a2w_errors": v_total_err,
            "by_region": {
                k: {
                    "errors": int(v_region_err[k]),
                    "frac_of_a2w": (v_region_err[k] / v_total_err) if v_total_err else 0.0,
                }
                for k in ("adjust_interior", "adjust_boundary")
            },
            "by_transition": {
                k: {
                    "errors": int(v_trans_err[k]),
                    "frac_of_a2w": (v_trans_err[k] / v_total_err) if v_total_err else 0.0,
                }
                for k in ("standard_wire_adj_read", "wire_adj_wire", "other_atypical")
            },
        }

    atypical_gt = trans_gt["wire_adj_wire"] + trans_gt["other_atypical"]
    atypical_err = trans_err["wire_adj_wire"] + trans_err["other_atypical"]

    return {
        "total_adj_windows": int(total_adj_windows),
        "total_a2w_errors": int(total_a2w_errors),
        "by_region": {
            k: {
                "gt_windows": int(region_gt[k]),
                "errors": int(region_err[k]),
                "frac_of_a2w": (region_err[k] / total_a2w_errors) if total_a2w_errors else 0.0,
                "error_rate_within_region": (region_err[k] / region_gt[k]) if region_gt[k] else 0.0,
            }
            for k in ("adjust_interior", "adjust_boundary")
        },
        "by_transition": {
            "standard_wire_adj_read": {
                "gt_windows": int(trans_gt["standard_wire_adj_read"]),
                "errors": int(trans_err["standard_wire_adj_read"]),
                "frac_of_a2w": (trans_err["standard_wire_adj_read"] / total_a2w_errors) if total_a2w_errors else 0.0,
                "error_rate_within_group": (
                    trans_err["standard_wire_adj_read"] / trans_gt["standard_wire_adj_read"]
                    if trans_gt["standard_wire_adj_read"]
                    else 0.0
                ),
            },
            "atypical_total": {
                "gt_windows": int(atypical_gt),
                "errors": int(atypical_err),
                "frac_of_a2w": (atypical_err / total_a2w_errors) if total_a2w_errors else 0.0,
                "error_rate_within_group": (atypical_err / atypical_gt) if atypical_gt else 0.0,
            },
            "wire_adj_wire": {
                "gt_windows": int(trans_gt["wire_adj_wire"]),
                "errors": int(trans_err["wire_adj_wire"]),
                "frac_of_a2w": (trans_err["wire_adj_wire"] / total_a2w_errors) if total_a2w_errors else 0.0,
                "error_rate_within_group": (
                    trans_err["wire_adj_wire"] / trans_gt["wire_adj_wire"] if trans_gt["wire_adj_wire"] else 0.0
                ),
            },
            "other_atypical": {
                "gt_windows": int(trans_gt["other_atypical"]),
                "errors": int(trans_err["other_atypical"]),
                "frac_of_a2w": (trans_err["other_atypical"] / total_a2w_errors) if total_a2w_errors else 0.0,
                "error_rate_within_group": (
                    trans_err["other_atypical"] / trans_gt["other_atypical"] if trans_gt["other_atypical"] else 0.0
                ),
            },
        },
        "by_exact_transition": {
            k: {
                "gt_windows": int(exact_trans_gt[k]),
                "errors": int(exact_trans_err[k]),
                "frac_of_a2w": (exact_trans_err[k] / total_a2w_errors) if total_a2w_errors else 0.0,
            }
            for k in sorted(exact_trans_gt.keys())
        },
        "per_video": per_video,
        "segments": segment_rows,
    }


def _fmt_metrics_row(label: str, m: dict[str, Any]) -> str:
    adj = m["adjust_instrument"]
    wire = m["wire_connect"]
    return (
        f"{label:28} {m['window_acc']:6.2%} {m['macro_f1']:6.2%} "
        f"{adj['precision']:6.2%} {adj['recall']:6.2%} {adj['f1']:6.2%} "
        f"{wire['precision']:6.2%} {wire['recall']:6.2%} {wire['f1']:6.2%} "
        f"{m['f1@0.25']:6.2%} {m['f1@0.50']:6.2%} {m['edit_score']:6.2%} "
        f"{m['adjust_to_wire']:5d} {m['wire_to_adjust']:5d}"
    )


def _fmt_margin_cell(s: dict[str, Any]) -> str:
    if not s or s.get("count", 0) == 0:
        return "n/a"
    return f"{s['mean']:+.2f}/{s['median']:+.2f}/{s['frac_gt_0']:.0%}"


def print_compact_tables(report: dict[str, Any]) -> None:
    hdr = (
        f"{'Variant':28} {'WinAcc':>6} {'MacF1':>6} "
        f"{'AdjP':>6} {'AdjR':>6} {'AdjF1':>6} "
        f"{'WireP':>6} {'WireR':>6} {'WireF1':>6} "
        f"{'F1@.25':>6} {'F1@.50':>6} {'Edit':>6} "
        f"{'A->W':>5} {'W->A':>5}"
    )
    ordered_names = report["variant_order"]
    variants = report["variants"]

    for decoder_name, title in (
        ("viterbi", "VITERBI (s=2.0, o=1.0, bg=0.5, conf=0.35, min_seg=1.0s)"),
        ("threshold", "THRESHOLD"),
    ):
        print(f"\n=== {title} :: DEV_ALL (3 videos) ===", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in ordered_names:
            print(_fmt_metrics_row(name, variants[name]["metrics"][decoder_name]["dev_all"]), flush=True)

        print(f"\n=== {title} :: SUITE_B (2 videos) ===", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in ordered_names:
            print(_fmt_metrics_row(name, variants[name]["metrics"][decoder_name]["suite_b"]), flush=True)

    print("\n=== PER-VIDEO :: VITERBI (s=2.0, o=1.0) ===", flush=True)
    for vid in report["datasets"]["dev_all"]:
        print(f"\n[{vid}]", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in ordered_names:
            m = variants[name]["metrics"]["viterbi"]["dev_all"]["per_video"][vid]
            print(_fmt_metrics_row(name, m), flush=True)

    print("\n=== PRE-DECODE MARGINS (mean / med / frac>0) :: DEV_ALL ===", flush=True)
    mhdr = f"{'Variant':28} {'adjust_interior':>20} {'adjust_boundary':>20} {'wire_interior':>20}"
    print(mhdr, flush=True)
    print("-" * len(mhdr), flush=True)
    for name in ordered_names:
        m = variants[name]["margins"]["dev_all"]["aggregate"]
        print(
            f"{name:28} {_fmt_margin_cell(m['adjust_interior']):>20} "
            f"{_fmt_margin_cell(m['adjust_boundary']):>20} {_fmt_margin_cell(m['wire_interior']):>20}",
            flush=True,
        )

    print("\n=== FAILURE-MODE BREAKDOWN (DEV_ALL adjust->wire errors) ===", flush=True)
    for cell_name in ("head_current+tcn_raw", "head_no_rgb+tcn_soft15"):
        for decoder_name in ("viterbi", "threshold"):
            fb = report["failure_mode_breakdown"][cell_name][decoder_name]
            tot = fb["total_a2w_errors"]
            reg = fb["by_region"]
            tr = fb["by_transition"]
            print(
                f"  [{cell_name} | {decoder_name}] total A->W={tot}/{fb['total_adj_windows']} | "
                f"interior={reg['adjust_interior']['errors']} ({reg['adjust_interior']['frac_of_a2w']:.1%}), "
                f"boundary={reg['adjust_boundary']['errors']} ({reg['adjust_boundary']['frac_of_a2w']:.1%}) | "
                f"std(W->A->R)={tr['standard_wire_adj_read']['errors']} ({tr['standard_wire_adj_read']['frac_of_a2w']:.1%}), "
                f"atypical={tr['atypical_total']['errors']} ({tr['atypical_total']['frac_of_a2w']:.1%}) "
                f"[W->A->W={tr['wire_adj_wire']['errors']} ({tr['wire_adj_wire']['frac_of_a2w']:.1%}), "
                f"other={tr['other_atypical']['errors']} ({tr['other_atypical']['frac_of_a2w']:.1%})]",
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

    from diagnose_adjust_vs_wire import (
        assert_not_blind_test,
        load_merged_electricity_videos,
        load_suite_a_video,
        write_json_atomic,
    )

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
    import train_hand_context_model as hand
    import train_temporal_segmentation as seg
    import train_universal_electricity_round as round_data
    from calibrate_hand_context_model import sharpen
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

    # 1. Load dev_all = Suite A + Suite B (strictly excluding blind test)
    suite_a = [load_suite_a_video(args.suite_a_annotations, device)]
    _train13, suite_b = load_merged_electricity_videos(args.merged_annotations, args.merged_features, device)
    dev_all = suite_a + suite_b
    dev_ids = [v["id"] for v in dev_all]
    if set(dev_ids) != set(EXPECTED_DEV_IDS):
        raise ValueError(f"Expected dev_all IDs {EXPECTED_DEV_IDS}, got {dev_ids}")
    print(f"[DATA] device={device} dev_all={dev_ids} suite_b={[v['id'] for v in suite_b]}", flush=True)

    # 2. Load candidate 5-seed window heads and 5-seed MS-TCN++
    candidate_cfg = joint_eval.load_mstcn2_config(args.mstcn2_dir)
    joint_eval.check_head_files(args.heads_dir)

    inputs = round_data.DinoInputs()
    inputs.add_many(suite_a, round_data.FROZEN_DINO_FEATURES)
    inputs.add_many(suite_b, args.merged_features / "dino")

    store = FrameFeatureStore(candidate_cfg["feature_set"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_a, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_b, args.merged_features / "dino")

    new_rgb, new_actions = round_data.load_members(args.heads_dir / "universal-v3", device)
    if new_actions != semantic.ACTIONS:
        raise ValueError("Candidate window head action vocabulary mismatch")
    new_dino = {
        arm: round_data.load_arm(args.heads_dir / "dino-candidate", arm, device)
        for arm in ("dino", "dinohand")
    }
    predict_mstcn2 = joint_eval.make_tcn_predictor(args.mstcn2_dir, candidate_cfg, store, device)

    # 3. Single cached forward pass per video on exact 0.5s serving grid
    pred_times_by_vid: dict[str, np.ndarray] = {}
    p_rgb_by_vid: dict[str, np.ndarray] = {}
    p_dino_by_vid: dict[str, np.ndarray] = {}
    p_dinohand_by_vid: dict[str, np.ndarray] = {}
    p_tcn_by_vid: dict[str, np.ndarray] = {}

    for video in dev_all:
        vid = video["id"]
        pt = served.window_times(len(video["rgb"]))
        if not len(pt):
            raise ValueError(f"{vid}: no serving windows")
        pred_times_by_vid[vid] = pt
        v_grid = {**video, "times": pt}

        p_rgb_by_vid[vid] = np.asarray(seg.window_head_probabilities(new_rgb, v_grid, device), dtype=np.float64)
        p_dino_by_vid[vid] = np.asarray(
            hand.probabilities(new_dino["dino"], inputs(v_grid, "dino"), device), dtype=np.float64
        )
        p_dinohand_by_vid[vid] = np.asarray(
            hand.probabilities(new_dino["dinohand"], inputs(v_grid, "dinohand"), device), dtype=np.float64
        )
        p_tcn_by_vid[vid] = np.asarray(predict_mstcn2(v_grid), dtype=np.float64)

    print(
        f"[INFER] single cached forward pass for {len(dev_all)} videos completed in {time.monotonic() - started:.1f}s",
        flush=True,
    )

    # 4. Build probability maps for 2x2 grid + 3 individual-head reference rows
    head_current_by_vid = {
        vid: sharpen(
            0.42 * p_rgb_by_vid[vid] + 0.29 * p_dino_by_vid[vid] + 0.29 * p_dinohand_by_vid[vid],
            HEAD_TEMPERATURE,
        )
        for vid in dev_ids
    }
    head_no_rgb_by_vid = {
        vid: sharpen(0.50 * p_dino_by_vid[vid] + 0.50 * p_dinohand_by_vid[vid], HEAD_TEMPERATURE)
        for vid in dev_ids
    }
    tcn_raw_by_vid = {vid: temper_probs(p_tcn_by_vid[vid], 1.0) for vid in dev_ids}
    tcn_soft15_by_vid = {vid: temper_probs(p_tcn_by_vid[vid], TCN_SOFT_TEMPERATURE) for vid in dev_ids}

    def fuse(heads_map: dict[str, np.ndarray], tcn_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {vid: (1.0 - W_MSTCN2) * heads_map[vid] + W_MSTCN2 * tcn_map[vid] for vid in dev_ids}

    variant_specs: list[tuple[str, dict[str, Any], dict[str, np.ndarray]]] = [
        (
            "head_current+tcn_raw",
            {"kind": "grid_2x2", "head": "head_current", "tcn": "tcn_raw", "t_tcn": 1.0, "w_mstcn2": W_MSTCN2},
            fuse(head_current_by_vid, tcn_raw_by_vid),
        ),
        (
            "head_current+tcn_soft15",
            {"kind": "grid_2x2", "head": "head_current", "tcn": "tcn_soft15", "t_tcn": TCN_SOFT_TEMPERATURE, "w_mstcn2": W_MSTCN2},
            fuse(head_current_by_vid, tcn_soft15_by_vid),
        ),
        (
            "head_no_rgb+tcn_raw",
            {"kind": "grid_2x2", "head": "head_no_rgb", "tcn": "tcn_raw", "t_tcn": 1.0, "w_mstcn2": W_MSTCN2},
            fuse(head_no_rgb_by_vid, tcn_raw_by_vid),
        ),
        (
            "head_no_rgb+tcn_soft15",
            {"kind": "grid_2x2", "head": "head_no_rgb", "tcn": "tcn_soft15", "t_tcn": TCN_SOFT_TEMPERATURE, "w_mstcn2": W_MSTCN2},
            fuse(head_no_rgb_by_vid, tcn_soft15_by_vid),
        ),
        (
            "rgb_only",
            {"kind": "ref_single_head", "head": "rgb_only", "tcn": None, "t_tcn": None, "w_mstcn2": 0.0},
            p_rgb_by_vid,
        ),
        (
            "dino_only",
            {"kind": "ref_single_head", "head": "dino_only", "tcn": None, "t_tcn": None, "w_mstcn2": 0.0},
            p_dino_by_vid,
        ),
        (
            "dinohand_only",
            {"kind": "ref_single_head", "head": "dinohand_only", "tcn": None, "t_tcn": None, "w_mstcn2": 0.0},
            p_dinohand_by_vid,
        ),
    ]

    # 5. Decoders (fixed Viterbi s=2.0, o=1.0 and threshold)
    protocol = build_protocol("electricity")
    allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})
    decode_threshold = joint_eval.make_decoders()["threshold"]

    def decode_viterbi(
        probs: np.ndarray,
        times: np.ndarray,
        proto: dict[str, Any],
        _allowed: list[str],
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        return tve.viterbi_protocol_decode(
            probs, times, semantic.ACTIONS, proto, return_states=True, **VITERBI_PARAMS,
        )

    decoders = {
        "viterbi": decode_viterbi,
        "threshold": decode_threshold,
    }

    # 6. Evaluate every cell + reference row
    variants_out: dict[str, Any] = {}
    failure_mode_breakdown: dict[str, dict[str, Any]] = {}

    for name, spec, probs_map in variant_specs:
        metrics_by_decoder: dict[str, dict[str, Any]] = {}
        aligned_dev_by_decoder: dict[str, dict[str, np.ndarray]] = {}

        for dec_name, dec_fn in decoders.items():
            dev_m, dev_aligned = evaluate_split_full(
                dev_all,
                probs_map,
                pred_times_by_vid,
                actions=semantic.ACTIONS,
                decode_fn=dec_fn,
                protocol=protocol,
                allowed=allowed,
            )
            sb_m, _ = evaluate_split_full(
                suite_b,
                probs_map,
                pred_times_by_vid,
                actions=semantic.ACTIONS,
                decode_fn=dec_fn,
                protocol=protocol,
                allowed=allowed,
            )
            metrics_by_decoder[dec_name] = {
                "dev_all": dev_m,
                "suite_b": sb_m,
            }
            aligned_dev_by_decoder[dec_name] = dev_aligned

        margins_dev = compute_margin_stats(dev_all, probs_map, pred_times_by_vid, semantic.ACTIONS)
        margins_sb = compute_margin_stats(suite_b, probs_map, pred_times_by_vid, semantic.ACTIONS)

        variants_out[name] = {
            "spec": spec,
            "metrics": metrics_by_decoder,
            "margins": {
                "dev_all": margins_dev,
                "suite_b": margins_sb,
            },
        }

        if spec["kind"] == "grid_2x2":
            failure_mode_breakdown[name] = {
                dec_name: compute_failure_mode_breakdown(dev_all, aligned_dev_by_decoder[dec_name], semantic.ACTIONS)
                for dec_name in ("viterbi", "threshold")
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
            "dev_all": dev_ids,
        },
        "config": {
            "w_mstcn2": W_MSTCN2,
            "head_temperature": HEAD_TEMPERATURE,
            "tcn_soft_temperature": TCN_SOFT_TEMPERATURE,
            "viterbi_params": VITERBI_PARAMS,
            "threshold_params": served.MSTCN2_POSTPROCESS_DEFAULTS.as_dict(),
        },
        "variant_order": [name for name, _, _ in variant_specs],
        "variants": variants_out,
        "failure_mode_breakdown": failure_mode_breakdown,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }

    write_json_atomic(output_path, report)
    print_compact_tables(report)
    print(f"\n[REPORT] saved to {output_path} ({report['elapsed_seconds']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
