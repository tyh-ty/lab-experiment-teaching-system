"""Time-grounded segment-level evaluation (tIoU F1, Edit Score, time-grounded step metrics)
and protocol-order-constrained Viterbi / DP temporal decoding.

Core metrics and Viterbi decoder are pure Python + NumPy (zero external dependencies).
The CLI runner (`main`) lazily imports torch / safetensors and project loaders to:
1. Grid-search Viterbi parameters strictly on 3-fold leave-source-out OOF probabilities
   (`output/mstcn2-dino-hand-rgb-20261126/oof_mstcn2.npz`) and persist
   `output/mstcn2-dino-hand-rgb-20261126/viterbi_selection.json` BEFORE touching holdout.
2. Evaluate three systems on the independent 19-video holdout set without retraining:
   (a) Served baseline v3+DINOv2 + legacy post-processing
   (b) Current default v3_dino_mstcn2 + mstcn2_calibrated post-processing
   (c) v3_dino_mstcn2 + protocol-order-constrained Viterbi decoding
   and persist `output/mstcn2-dino-hand-rgb-20261126/tiou_viterbi_report.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

IGNORED_LABELS = frozenset({"background", "unknown"})
DEFAULT_THRESHOLDS = (0.10, 0.25, 0.50)

STAY_BONUS_GRID = (1.0, 1.5, 2.0)
ORDER_PENALTY_GRID = (0.5, 1.0, 2.0)
BACKGROUND_BIAS_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
MINIMUM_CONFIDENCE_GRID = (0.35, 0.40, 0.45, 0.50)
MIN_SEG_GRID = (1.0,)


def stride_of(times: np.ndarray, default: float = 0.5) -> float:
    """Estimate median timestamp stride in seconds."""
    arr = np.asarray(times, dtype=np.float64)
    if len(arr) <= 1:
        return float(default)
    diffs = np.diff(arr)
    pos = diffs[diffs > 1e-9]
    return float(np.median(pos)) if len(pos) else float(default)


def labels_to_segments(
    labels: Sequence[int] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    actions: Sequence[str],
    *,
    stride: float | None = None,
    ignore_labels: Sequence[str] | set[str] | frozenset[str] = IGNORED_LABELS,
    min_segment_seconds: float = 0.0,
) -> list[dict[str, Any]]:
    """Convert per-window integer action labels + timestamps into contiguous segments."""
    label_arr = np.asarray(labels, dtype=np.int64)
    time_arr = np.asarray(times, dtype=np.float64)
    if len(label_arr) != len(time_arr):
        raise ValueError(f"labels ({len(label_arr)}) and times ({len(time_arr)}) length mismatch")
    if len(label_arr) == 0:
        return []

    dt = stride_of(time_arr) if stride is None else float(stride)
    ignored = set(ignore_labels)
    segments: list[dict[str, Any]] = []
    start = 0
    n = len(label_arr)
    gap_limit = dt * 1.5 + 1e-6

    for idx in range(1, n + 1):
        same_run = (
            idx < n
            and label_arr[idx] == label_arr[start]
            and (time_arr[idx] - time_arr[idx - 1]) <= gap_limit
        )
        if same_run:
            continue
        cls_idx = int(label_arr[start])
        if 0 <= cls_idx < len(actions):
            label = str(actions[cls_idx])
            if label not in ignored:
                begin = max(0.0, float(time_arr[start]) - dt)
                end = float(time_arr[idx - 1])
                if end - begin >= min_segment_seconds and end > begin:
                    segments.append(
                        {
                            "label": label,
                            "start": round(begin, 2),
                            "end": round(end, 2),
                        }
                    )
        start = idx
    return segments


def segment_overlap(seg_a: dict[str, Any], seg_b: dict[str, Any]) -> float:
    """Return temporal intersection length in seconds between two segments."""
    a_start, a_end = float(seg_a["start"]), float(seg_a["end"])
    b_start, b_end = float(seg_b["start"]), float(seg_b["end"])
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def segment_tiou(seg_a: dict[str, Any], seg_b: dict[str, Any]) -> float:
    """Return temporal Intersection-over-Union (tIoU) between two segments."""
    a_start, a_end = float(seg_a["start"]), float(seg_a["end"])
    b_start, b_end = float(seg_b["start"]), float(seg_b["end"])
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a_end - a_start) + max(0.0, b_end - b_start) - inter
    return float(inter / union) if union > 0.0 else 0.0


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping or touching [start, end] intervals."""
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return []
    merged = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def _interval_sets_overlap(
    segs_a: Sequence[dict[str, Any]],
    segs_b: Sequence[dict[str, Any]],
) -> float:
    """Total overlap duration in seconds between the unions of two segment lists."""
    merged_a = _merge_intervals([(float(s["start"]), float(s["end"])) for s in segs_a])
    merged_b = _merge_intervals([(float(s["start"]), float(s["end"])) for s in segs_b])
    i = j = 0
    total = 0.0
    while i < len(merged_a) and j < len(merged_b):
        s_a, e_a = merged_a[i]
        s_b, e_b = merged_b[j]
        ov = min(e_a, e_b) - max(s_a, s_b)
        if ov > 0.0:
            total += ov
        if e_a < e_b:
            i += 1
        else:
            j += 1
    return float(total)


def _filter_segments(
    segs: Sequence[dict[str, Any]],
    ignore_labels: Sequence[str] | set[str] | frozenset[str] = IGNORED_LABELS,
) -> list[dict[str, Any]]:
    ignored = set(ignore_labels)
    return [
        s
        for s in segs
        if s.get("label") not in ignored and float(s["end"]) > float(s["start"])
    ]


def segment_f1_at_tiou(
    pred_segs: Sequence[dict[str, Any]],
    gt_segs: Sequence[dict[str, Any]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[float, dict[str, float | int]]:
    """Standard temporal action segmentation segment-level F1@tIoU.

    Uses same-label one-to-one greedy matching in descending order of tIoU >= theta.
    Returns a dict mapping each threshold theta -> {f1, precision, recall, tp, fp, fn}.
    """
    preds = _filter_segments(pred_segs)
    gts = _filter_segments(gt_segs)

    # Precompute all same-label positive-tIoU candidate pairs
    pairs: list[tuple[float, int, int]] = []
    for i, p in enumerate(preds):
        p_label = p["label"]
        for j, g in enumerate(gts):
            if g["label"] != p_label:
                continue
            iou = segment_tiou(p, g)
            if iou > 0.0:
                pairs.append((iou, i, j))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    results: dict[float, dict[str, float | int]] = {}
    for theta in thresholds:
        th = float(theta)
        used_p: set[int] = set()
        used_g: set[int] = set()
        tp = 0
        for iou, i, j in pairs:
            if iou < th - 1e-12:
                break
            if i in used_p or j in used_g:
                continue
            used_p.add(i)
            used_g.add(j)
            tp += 1
        fp = len(preds) - tp
        fn = len(gts) - tp
        if tp == 0 and fp == 0 and fn == 0:
            precision = recall = f1 = 1.0
        else:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        results[th] = {
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
    return results


def _collapse_consecutive(labels: Sequence[str]) -> list[str]:
    collapsed: list[str] = []
    for lbl in labels:
        if not collapsed or collapsed[-1] != lbl:
            collapsed.append(lbl)
    return collapsed


def edit_score(
    pred_segs: Sequence[dict[str, Any]],
    gt_segs: Sequence[dict[str, Any]],
) -> float:
    """Normalized Levenshtein edit similarity (0~1) after collapsing consecutive duplicates."""
    preds = sorted(_filter_segments(pred_segs), key=lambda s: (float(s["start"]), float(s["end"])))
    gts = sorted(_filter_segments(gt_segs), key=lambda s: (float(s["start"]), float(s["end"])))
    p_seq = _collapse_consecutive([str(s["label"]) for s in preds])
    g_seq = _collapse_consecutive([str(s["label"]) for s in gts])

    m, n = len(p_seq), len(g_seq)
    if m == 0 and n == 0:
        return 1.0
    if m == 0 or n == 0:
        return 0.0

    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    dp[:, 0] = np.arange(m + 1, dtype=np.int32)
    dp[0, :] = np.arange(n + 1, dtype=np.int32)
    for i in range(1, m + 1):
        pi = p_seq[i - 1]
        for j in range(1, n + 1):
            cost = 0 if pi == g_seq[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    dist = int(dp[m, n])
    return float(max(0.0, 1.0 - dist / max(m, n)))


def time_grounded_step_metrics(
    pred_segs: Sequence[dict[str, Any]],
    gt_segs: Sequence[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    min_tiou: float = 0.20,
    min_overlap_s: float = 1.0,
    min_evidence_seconds: float = 1.0,
) -> dict[str, Any]:
    """Compare legacy step detection (>=1s anywhere in video) vs time-grounded step detection.

    Time-grounded rule: for a step whose GT evidence is present (>= min_evidence_seconds),
    a predicted step is a grounded hit only if at least one predicted evidence segment overlaps
    a GT evidence segment of that step with overlap >= min_overlap_s OR tIoU >= min_tiou
    (or total temporal overlap between predicted and GT evidence for that step >= min_overlap_s).
    A step that counts as a hit under the legacy rule but fails the time-grounded rule is counted
    as `wrong_time_hits` ("旧口径算中但时间完全指错").
    """
    preds = _filter_segments(pred_segs)
    gts = _filter_segments(gt_segs)

    step_rows: list[dict[str, Any]] = []
    legacy_hit = legacy_miss = legacy_false = legacy_reject = 0
    grounded_hit = wrong_time_hits = 0

    for step in protocol.get("steps", []):
        accepted = set(step.get("acceptedLabels") or [])
        if not accepted:
            continue
        step_gt = [s for s in gts if s["label"] in accepted]
        step_pred = [s for s in preds if s["label"] in accepted]

        gt_seconds = float(sum(float(s["end"]) - float(s["start"]) for s in step_gt))
        pred_seconds = float(sum(float(s["end"]) - float(s["start"]) for s in step_pred))
        truth_present = gt_seconds >= min_evidence_seconds
        legacy_detected = pred_seconds >= min_evidence_seconds

        best_overlap_s = 0.0
        best_tiou = 0.0
        total_overlap_s = _interval_sets_overlap(step_pred, step_gt) if (step_pred and step_gt) else 0.0
        for p in step_pred:
            for g in step_gt:
                ov = segment_overlap(p, g)
                iou = segment_tiou(p, g)
                if ov > best_overlap_s:
                    best_overlap_s = ov
                if iou > best_tiou:
                    best_tiou = iou

        time_matched = (
            best_overlap_s >= min_overlap_s - 1e-9
            or best_tiou >= min_tiou - 1e-9
            or total_overlap_s >= min_overlap_s - 1e-9
        )

        is_grounded_hit = bool(truth_present and legacy_detected and time_matched)
        is_wrong_time = bool(truth_present and legacy_detected and not time_matched)

        if truth_present and legacy_detected:
            legacy_hit += 1
            if is_grounded_hit:
                grounded_hit += 1
            else:
                wrong_time_hits += 1
        elif truth_present and not legacy_detected:
            legacy_miss += 1
        elif not truth_present and legacy_detected:
            legacy_false += 1
        else:
            legacy_reject += 1

        step_rows.append(
            {
                "step_id": step.get("id"),
                "step": step.get("name"),
                "truth": truth_present,
                "legacy_detected": legacy_detected,
                "grounded_hit": is_grounded_hit,
                "wrong_time": is_wrong_time,
                "gt_seconds": round(gt_seconds, 2),
                "pred_seconds": round(pred_seconds, 2),
                "best_overlap_s": round(best_overlap_s, 2),
                "total_overlap_s": round(total_overlap_s, 2),
                "best_tiou": round(best_tiou, 4),
            }
        )

    total = len(step_rows)
    truth_pos = legacy_hit + legacy_miss
    pred_pos = legacy_hit + legacy_false
    grounded_miss = legacy_miss + wrong_time_hits
    grounded_false = legacy_false + wrong_time_hits

    return {
        "total_steps": total,
        "legacy": {
            "agreement": (legacy_hit + legacy_reject) / max(1, total),
            "recall": legacy_hit / max(1, truth_pos) if truth_pos else 1.0,
            "precision": legacy_hit / max(1, pred_pos) if pred_pos else 1.0,
            "hit": legacy_hit,
            "miss": legacy_miss,
            "false": legacy_false,
            "reject": legacy_reject,
        },
        "grounded": {
            "agreement": (grounded_hit + legacy_reject) / max(1, total),
            "recall": grounded_hit / max(1, truth_pos) if truth_pos else 1.0,
            "precision": grounded_hit / max(1, pred_pos) if pred_pos else 1.0,
            "hit": grounded_hit,
            "miss": grounded_miss,
            "false": legacy_false,
            "false_or_wrong_time": grounded_false,
            "reject": legacy_reject,
            "wrong_time_hits": wrong_time_hits,
        },
        "steps": step_rows,
    }


def _protocol_reverse_pairs(protocol: dict[str, Any]) -> set[tuple[str, str]]:
    """Compute (later_label, earlier_label) pairs that violate transitive `after` dependencies."""
    steps_list = protocol.get("steps", [])
    preds_by_id: dict[str, set[str]] = {
        str(s["id"]): set(s.get("after") or []) for s in steps_list if "id" in s
    }

    # Transitive closure of `after`
    ancestors: dict[str, set[str]] = {}
    for sid in preds_by_id:
        visited: set[str] = set()
        stack = list(preds_by_id[sid])
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(preds_by_id.get(cur, ()))
        ancestors[sid] = visited

    labels_by_id = {
        str(s["id"]): set(s.get("acceptedLabels") or []) for s in steps_list if "id" in s
    }

    # Collect label-level prerequisite relations; ignore ambiguous pairs where
    # two steps share labels or have opposite/cyclic order.
    forward_pairs: set[tuple[str, str]] = set()
    for later_id, anc_ids in ancestors.items():
        later_labels = labels_by_id.get(later_id, set())
        for earlier_id in anc_ids:
            earlier_labels = labels_by_id.get(earlier_id, set())
            for e_lbl in earlier_labels:
                for l_lbl in later_labels:
                    if e_lbl != l_lbl and e_lbl not in later_labels and l_lbl not in earlier_labels:
                        forward_pairs.add((e_lbl, l_lbl))

    # A transition (src -> dst) is reverse-order if (dst, src) is a forward prerequisite
    # and (src, dst) is NOT also a forward prerequisite.
    reverse_pairs: set[tuple[str, str]] = set()
    for earlier_lbl, later_lbl in forward_pairs:
        if (later_lbl, earlier_lbl) not in forward_pairs:
            reverse_pairs.add((later_lbl, earlier_lbl))
    return reverse_pairs


def viterbi_protocol_decode(
    probabilities: np.ndarray,
    times: Sequence[float] | np.ndarray,
    actions: Sequence[str],
    protocol: dict[str, Any],
    *,
    stay_bonus: float = 1.0,
    order_penalty: float = 1.0,
    background_bias: float = 0.0,
    minimum_confidence: float = 0.0,
    min_segment_seconds: float = 1.5,
    background_label: str = "background",
    eps: float = 1e-6,
    return_states: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], np.ndarray]:
    """Protocol-order-constrained Viterbi / DP decoder on window probability matrix.

    State space: [background] + protocol allowed actions (present in `actions`).
    Emission score:
      - log(clip(sub_p, eps, 1.0)) with +background_bias added to the background state
        to raise the threshold for entering foreground actions.
    Transition score matrix T[prev, curr]:
      - T[s, s] = +stay_bonus (suppresses short fragmented over-segmentation)
      - T[bg, a] = T[a, bg] = 0.0 (allows switching freely to/from background & repeating actions)
      - T[a, b] = -order_penalty when jumping directly from `a` back to its `after` prerequisite `b`
      - T[a, b] = 0.0 otherwise
    Post-decode segment gating:
      - Drops foreground segments shorter than `min_segment_seconds` or with mean foreground
        probability `< minimum_confidence`.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    time_arr = np.asarray(times, dtype=np.float64)
    if len(probs) != len(time_arr):
        raise ValueError(f"probabilities ({len(probs)}) and times ({len(time_arr)}) length mismatch")
    if len(probs) == 0:
        empty_states = np.zeros(0, dtype=np.int64)
        return ([], empty_states) if return_states else []

    action_to_idx = {str(a): i for i, a in enumerate(actions)}
    allowed: list[str] = []
    seen: set[str] = set()
    for step in protocol.get("steps", []):
        for lbl in step.get("acceptedLabels") or []:
            if lbl in action_to_idx and lbl != background_label and lbl not in seen:
                seen.add(lbl)
                allowed.append(lbl)

    state_labels: list[str] = []
    if background_label in action_to_idx:
        state_labels.append(background_label)
    state_labels.extend(allowed)
    if not state_labels:
        raise ValueError("No protocol actions or background label found in actions vocabulary")

    state_action_indices = np.asarray([action_to_idx[lbl] for lbl in state_labels], dtype=np.int64)
    sub_p = probs[:, state_action_indices]
    sub_p = sub_p / np.maximum(sub_p.sum(axis=1, keepdims=True), 1e-12)
    log_emit = np.log(np.clip(sub_p, eps, 1.0))
    if background_bias != 0.0 and background_label in state_labels:
        bg_state_idx = state_labels.index(background_label)
        log_emit[:, bg_state_idx] += float(background_bias)

    n_steps, n_states = log_emit.shape
    trans = np.zeros((n_states, n_states), dtype=np.float64)
    np.fill_diagonal(trans, float(stay_bonus))

    reverse_pairs = _protocol_reverse_pairs(protocol)
    if order_penalty != 0.0 and reverse_pairs:
        for i, src_lbl in enumerate(state_labels):
            if src_lbl == background_label:
                continue
            for j, dst_lbl in enumerate(state_labels):
                if i == j or dst_lbl == background_label:
                    continue
                if (src_lbl, dst_lbl) in reverse_pairs:
                    trans[i, j] = -float(order_penalty)

    dp = np.empty((n_steps, n_states), dtype=np.float64)
    backptr = np.empty((n_steps, n_states), dtype=np.int32)
    dp[0] = log_emit[0]
    state_arange = np.arange(n_states)

    for t in range(1, n_steps):
        scores = dp[t - 1][:, None] + trans
        best_prev = np.argmax(scores, axis=0)
        backptr[t] = best_prev
        dp[t] = scores[best_prev, state_arange] + log_emit[t]

    path = np.empty(n_steps, dtype=np.int32)
    path[n_steps - 1] = int(np.argmax(dp[n_steps - 1]))
    for t in range(n_steps - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    decoded_action_indices = state_action_indices[path]

    # Merge contiguous non-background runs into observations matching recognize/to_observations format
    dt = stride_of(time_arr)
    gap_limit = dt * 1.5 + 1e-6
    observations: list[dict[str, Any]] = []
    start = 0
    for idx in range(1, n_steps + 1):
        same_run = (
            idx < n_steps
            and path[idx] == path[start]
            and (time_arr[idx] - time_arr[idx - 1]) <= gap_limit
        )
        if same_run:
            continue
        s_idx = int(path[start])
        label = state_labels[s_idx]
        if label != background_label:
            begin = max(0.0, float(time_arr[start]) - dt)
            end = float(time_arr[idx - 1])
            if end - begin >= float(min_segment_seconds) - 1e-9 and end > begin:
                conf = float(sub_p[start:idx, s_idx].mean())
                if conf >= float(minimum_confidence) - 1e-12:
                    observations.append(
                        {
                            "id": f"action-{len(observations) + 1}",
                            "label": label,
                            "start": round(begin, 2),
                            "end": round(end, 2),
                            "confidence": round(conf, 4),
                            "source": "universal-action-model",
                        }
                    )
        start = idx

    if return_states:
        return observations, decoded_action_indices
    return observations


def aggregate_video_evaluations(
    video_records: Sequence[dict[str, Any]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Aggregate window accuracy, F1@tIoU (micro + macro), Edit Score, and legacy/grounded step metrics."""
    total_windows = sum(int(r["window_total"]) for r in video_records)
    correct_windows = sum(int(r["window_correct"]) for r in video_records)
    window_acc = correct_windows / max(1, total_windows)

    f1_micro: dict[str, dict[str, float | int]] = {}
    f1_macro: dict[str, float] = {}
    for theta in thresholds:
        th = float(theta)
        key = f"f1@{th:.2f}"
        tp = sum(int(r["f1"][th]["tp"]) for r in video_records)
        fp = sum(int(r["f1"][th]["fp"]) for r in video_records)
        fn = sum(int(r["f1"][th]["fn"]) for r in video_records)
        if tp == 0 and fp == 0 and fn == 0:
            prec = rec = f1 = 1.0
        else:
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1_micro[key] = {
            "f1": float(f1),
            "precision": float(prec),
            "recall": float(rec),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
        f1_macro[key] = float(np.mean([r["f1"][th]["f1"] for r in video_records])) if video_records else 0.0

    edit_mean = float(np.mean([r["edit_score"] for r in video_records])) if video_records else 0.0

    total_steps = sum(int(r["step_metrics"]["total_steps"]) for r in video_records)
    leg_hit = sum(int(r["step_metrics"]["legacy"]["hit"]) for r in video_records)
    leg_miss = sum(int(r["step_metrics"]["legacy"]["miss"]) for r in video_records)
    leg_false = sum(int(r["step_metrics"]["legacy"]["false"]) for r in video_records)
    leg_rej = sum(int(r["step_metrics"]["legacy"]["reject"]) for r in video_records)

    grd_hit = sum(int(r["step_metrics"]["grounded"]["hit"]) for r in video_records)
    wrong_time = sum(int(r["step_metrics"]["grounded"]["wrong_time_hits"]) for r in video_records)
    grd_miss = leg_miss + wrong_time
    truth_pos = leg_hit + leg_miss
    pred_pos = leg_hit + leg_false

    return {
        "videos": len(video_records),
        "window_acc": float(window_acc),
        "window_correct": int(correct_windows),
        "window_total": int(total_windows),
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "edit_score": edit_mean,
        "total_steps": int(total_steps),
        "legacy_step": {
            "agreement": (leg_hit + leg_rej) / max(1, total_steps),
            "recall": leg_hit / max(1, truth_pos) if truth_pos else 1.0,
            "precision": leg_hit / max(1, pred_pos) if pred_pos else 1.0,
            "hit": int(leg_hit),
            "miss": int(leg_miss),
            "false": int(leg_false),
            "reject": int(leg_rej),
        },
        "grounded_step": {
            "agreement": (grd_hit + leg_rej) / max(1, total_steps),
            "recall": grd_hit / max(1, truth_pos) if truth_pos else 1.0,
            "precision": grd_hit / max(1, pred_pos) if pred_pos else 1.0,
            "hit": int(grd_hit),
            "miss": int(grd_miss),
            "false": int(leg_false),
            "false_or_wrong_time": int(leg_false + wrong_time),
            "reject": int(leg_rej),
            "wrong_time_hits": int(wrong_time),
        },
    }


def align_predictions_to_times(
    pred_states: np.ndarray,
    pred_times: np.ndarray,
    gt_times: np.ndarray,
) -> np.ndarray:
    """Nearest-timestamp alignment of predicted window states onto GT timestamps."""
    if len(gt_times) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(pred_times) == 0:
        return np.zeros(len(gt_times), dtype=np.int64)
    idx = np.searchsorted(pred_times, gt_times, side="left")
    idx = np.clip(idx, 0, len(pred_times) - 1)
    prev_idx = np.maximum(idx - 1, 0)
    choose_prev = np.abs(gt_times - pred_times[prev_idx]) <= np.abs(pred_times[idx] - gt_times)
    nearest = np.where(choose_prev, prev_idx, idx)
    return pred_states[nearest]


def _selection_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _evaluate_single_video_record(
    video_id: str,
    experiment: str,
    protocol: dict[str, Any],
    gt_labels: np.ndarray,
    gt_times: np.ndarray,
    gt_segs: list[dict[str, Any]],
    pred_segs: list[dict[str, Any]],
    pred_states: np.ndarray,
    pred_times: np.ndarray,
) -> dict[str, Any]:
    aligned_pred = align_predictions_to_times(pred_states, pred_times, gt_times)
    window_correct = int((aligned_pred == gt_labels).sum())
    window_total = int(len(gt_labels))
    f1 = segment_f1_at_tiou(pred_segs, gt_segs, DEFAULT_THRESHOLDS)
    edit = edit_score(pred_segs, gt_segs)
    step_metrics = time_grounded_step_metrics(pred_segs, gt_segs, protocol)
    return {
        "video": video_id,
        "experiment": experiment,
        "window_correct": window_correct,
        "window_total": window_total,
        "window_acc": window_correct / max(1, window_total),
        "f1": f1,
        "edit_score": edit,
        "step_metrics": step_metrics,
        "pred_segment_count": len(pred_segs),
        "gt_segment_count": len(gt_segs),
    }


def _serialize_video_record(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "video": rec["video"],
        "experiment": rec["experiment"],
        "window_acc": rec["window_acc"],
        "window_correct": rec["window_correct"],
        "window_total": rec["window_total"],
        "f1": {f"f1@{k:.2f}": v for k, v in rec["f1"].items()},
        "edit_score": rec["edit_score"],
        "pred_segment_count": rec["pred_segment_count"],
        "gt_segment_count": rec["gt_segment_count"],
        "step_metrics": rec["step_metrics"],
    }


def _per_experiment_breakdown(video_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_exp: dict[str, list[dict[str, Any]]] = {}
    for rec in video_records:
        by_exp.setdefault(rec["experiment"], []).append(rec)
    return {
        exp: aggregate_video_evaluations(recs, DEFAULT_THRESHOLDS)
        for exp, recs in sorted(by_exp.items())
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "ml"))
    sys.path.insert(0, str(root / "backend"))

    import torch
    import cv_postprocess as cv
    import cv_postprocess_mstcn2 as cv_m
    import evaluate_universal_steps as steps_eval
    import postprocess_defaults
    import predict_universal_video as served
    import train_temporal_segmentation as temporal
    import train_universal_semantic_model as semantic
    from experiment_evaluation import _PROTOCOLS, build_protocol
    from lab_operation_image_probe import load_backbone
    from mstcn2_model import FrameFeatureStore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=root / "output/mstcn2-dino-hand-rgb-20261126",
    )
    parser.add_argument(
        "--deployed-dir",
        type=Path,
        default=root / "backend/models/mstcn2-dino-hand-rgb",
    )
    parser.add_argument(
        "--oof-cache",
        type=Path,
        default=root / "output/mstcn2-dino-hand-rgb-20261126/oof_mstcn2.npz",
    )
    parser.add_argument(
        "--dino-features",
        type=Path,
        default=root / "output/dinov2-20261102/features",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=root / "output/dataset-audit-20261102-claude/split.csv",
    )
    args = parser.parse_args()

    started = time.monotonic()
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    primary_blend = float(config["blend"])
    actions = list(config["actions"])

    # 1. Load cached 3-fold OOF probabilities (zero retraining)
    with np.load(args.oof_cache, allow_pickle=False) as stored:
        if list(stored["actions"]) != actions:
            raise ValueError("oof_mstcn2.npz actions mismatch config.json")
        oof_vids = stored["video"]
        oof_times = stored["time"]
        oof_truth = stored["truth"]
        oof_fold = stored["fold"]
        oof_seg = stored["mstcn2"]
        oof_base = stored["base_v3_dino"]

    frames_map: dict[str, str] = {}
    with args.split_csv.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                frames_map[row["video_id"]] = row["frames_dir"]

    protocols_set = set(_PROTOCOLS)
    oof_items: list[dict[str, Any]] = []
    seen_vids: list[str] = []
    for vid in oof_vids:
        if not seen_vids or seen_vids[-1] != vid:
            seen_vids.append(str(vid))
    # Preserve unique video order
    unique_oof_vids = list(dict.fromkeys(seen_vids))

    for vid in unique_oof_vids:
        exp = cv.experiment_for(vid, frames_map.get(vid, ""), protocols_set)
        if not exp:
            continue
        mask = oof_vids == vid
        t_arr = oof_times[mask].astype(np.float64)
        y_arr = oof_truth[mask].astype(np.int64)
        p_base = oof_base[mask].astype(np.float32)
        p_seg = oof_seg[mask].astype(np.float32)
        p_blend = primary_blend * p_seg + (1.0 - primary_blend) * p_base
        proto = build_protocol(exp)
        allowed = temporal.allowed_for(exp)
        gt_segs = labels_to_segments(y_arr, t_arr, actions)
        oof_items.append(
            {
                "video": vid,
                "experiment": exp,
                "protocol": proto,
                "allowed": allowed,
                "fold": int(oof_fold[mask][0]),
                "times": t_arr,
                "labels": y_arr,
                "gt_segs": gt_segs,
                "p_base": p_base,
                "p_blend": p_blend,
            }
        )
    print(f"[OOF] Loaded {len(oof_items)} protocol-mapped OOF videos from {args.oof_cache}", flush=True)

    # Helper to run served recognize() + state extraction
    def run_served_postprocess(
        probs: np.ndarray,
        times: np.ndarray,
        allowed: list[str],
        pp: postprocess_defaults.PostprocessDefaults,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        restricted = served.restrict(probs, actions, allowed)
        smoothed = served.smooth(restricted, smoothing_windows=pp.smoothing_windows)
        pred_states = smoothed.argmax(1).astype(np.int64)
        obs = served.to_observations(
            smoothed,
            times,
            actions,
            minimum_confidence=pp.minimum_confidence,
            minimum_segment_seconds=pp.minimum_segment_seconds,
        )
        return obs, pred_states

    legacy_pp = postprocess_defaults.legacy_params()
    mstcn2_cal_pp = postprocess_defaults.mstcn2_calibrated_params()

    # Evaluate OOF baselines (a) and (b) under the new time-grounded metrics
    oof_rec_a = []
    oof_rec_b = []
    for item in oof_items:
        obs_a, st_a = run_served_postprocess(item["p_base"], item["times"], item["allowed"], legacy_pp)
        oof_rec_a.append(
            _evaluate_single_video_record(
                item["video"], item["experiment"], item["protocol"],
                item["labels"], item["times"], item["gt_segs"], obs_a, st_a, item["times"],
            )
        )
        obs_b, st_b = run_served_postprocess(item["p_blend"], item["times"], item["allowed"], mstcn2_cal_pp)
        oof_rec_b.append(
            _evaluate_single_video_record(
                item["video"], item["experiment"], item["protocol"],
                item["labels"], item["times"], item["gt_segs"], obs_b, st_b, item["times"],
            )
        )
    oof_summary_a = aggregate_video_evaluations(oof_rec_a)
    oof_summary_b = aggregate_video_evaluations(oof_rec_b)
    print(
        f"[OOF] (a) v3+DINOv2 legacy: F1@0.25={oof_summary_a['f1_micro']['f1@0.25']['f1']:.4f} "
        f"Edit={oof_summary_a['edit_score']:.4f} "
        f"LegacyAgree={oof_summary_a['legacy_step']['agreement']:.4f} "
        f"GroundedAgree={oof_summary_a['grounded_step']['agreement']:.4f} "
        f"WrongTime={oof_summary_a['grounded_step']['wrong_time_hits']}",
        flush=True,
    )
    print(
        f"[OOF] (b) MS-TCN++ calibrated: F1@0.25={oof_summary_b['f1_micro']['f1@0.25']['f1']:.4f} "
        f"Edit={oof_summary_b['edit_score']:.4f} "
        f"LegacyAgree={oof_summary_b['legacy_step']['agreement']:.4f} "
        f"GroundedAgree={oof_summary_b['grounded_step']['agreement']:.4f} "
        f"WrongTime={oof_summary_b['grounded_step']['wrong_time_hits']}",
        flush=True,
    )

    # 2. Strict OOF Grid Search for Gated Viterbi parameters
    max_false = int(oof_summary_b["grounded_step"]["false"])
    max_wrong_time = int(oof_summary_b["grounded_step"]["wrong_time_hits"])

    trials: list[dict[str, Any]] = []
    for stay_b, ord_p, bg_bias, min_conf, min_seg in itertools.product(
        STAY_BONUS_GRID,
        ORDER_PENALTY_GRID,
        BACKGROUND_BIAS_GRID,
        MINIMUM_CONFIDENCE_GRID,
        MIN_SEG_GRID,
    ):
        recs = []
        for item in oof_items:
            obs, states = viterbi_protocol_decode(
                item["p_blend"],
                item["times"],
                actions,
                item["protocol"],
                stay_bonus=stay_b,
                order_penalty=ord_p,
                background_bias=bg_bias,
                minimum_confidence=min_conf,
                min_segment_seconds=min_seg,
                return_states=True,
            )
            recs.append(
                _evaluate_single_video_record(
                    item["video"], item["experiment"], item["protocol"],
                    item["labels"], item["times"], item["gt_segs"], obs, states, item["times"],
                )
            )
        agg = aggregate_video_evaluations(recs)
        f1_25 = agg["f1_micro"]["f1@0.25"]["f1"]
        grd_agree = agg["grounded_step"]["agreement"]
        objective = float(f1_25 + grd_agree)
        oof_false = int(agg["grounded_step"]["false"])
        oof_wrong_time = int(agg["grounded_step"]["wrong_time_hits"])
        feasible = (oof_false <= max_false) and (oof_wrong_time <= max_wrong_time)
        trials.append(
            {
                "params": {
                    "stay_bonus": float(stay_b),
                    "order_penalty": float(ord_p),
                    "background_bias": float(bg_bias),
                    "minimum_confidence": float(min_conf),
                    "min_segment_seconds": float(min_seg),
                },
                "feasible": bool(feasible),
                "objective_f1_025_plus_grounded_agree": objective,
                "summary": agg,
            }
        )

    def trial_rank_key(t: dict[str, Any]) -> tuple:
        s = t["summary"]
        return (
            1 if t["feasible"] else 0,
            round(float(t["objective_f1_025_plus_grounded_agree"]), 9),
            round(float(s["grounded_step"]["agreement"]), 9),
            round(float(s["f1_micro"]["f1@0.25"]["f1"]), 9),
            round(float(s["edit_score"]), 9),
            -int(s["grounded_step"]["false"]),
            -int(s["grounded_step"]["wrong_time_hits"]),
        )

    feasible_trials = [t for t in trials if t["feasible"]]
    ranked_trials = sorted(trials, key=trial_rank_key, reverse=True)
    selected_trial = ranked_trials[0]
    sel_params = selected_trial["params"]

    # Persist viterbi_gated_selection.json BEFORE touching held-out videos
    selection_payload = {
        "protocol": {
            "oof_cache": str(args.oof_cache.relative_to(root)),
            "mapped_oof_videos": len(oof_items),
            "blend": primary_blend,
            "objective": "maximize OOF micro F1@0.25 + time_grounded_step_agreement subject to false <= b and wrong_time_hits <= b",
            "constraints": {
                "max_oof_false": max_false,
                "max_oof_wrong_time_hits": max_wrong_time,
                "feasible_count": len(feasible_trials),
                "total_trials": len(trials),
            },
            "grid": {
                "stay_bonus": list(STAY_BONUS_GRID),
                "order_penalty": list(ORDER_PENALTY_GRID),
                "background_bias": list(BACKGROUND_BIAS_GRID),
                "minimum_confidence": list(MINIMUM_CONFIDENCE_GRID),
                "min_segment_seconds": list(MIN_SEG_GRID),
            },
        },
        "oof_baselines": {
            "a_v3_dino_legacy": oof_summary_a,
            "b_mstcn2_calibrated": oof_summary_b,
        },
        "selected": selected_trial,
        "top10": ranked_trials[:10],
        "all_trials": trials,
    }
    selection_payload["sha256"] = _selection_sha256(
        {
            "blend": primary_blend,
            "selected_params": sel_params,
            "objective": round(selected_trial["objective_f1_025_plus_grounded_agree"], 9),
        }
    )
    selection_path = args.model_dir / "viterbi_gated_selection.json"
    selection_path.write_text(json.dumps(selection_payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"[SELECT] Wrote {selection_path} | feasible={len(feasible_trials)}/{len(trials)} "
        f"best={sel_params} "
        f"obj={selected_trial['objective_f1_025_plus_grounded_agree']:.4f} "
        f"F1@0.25={selected_trial['summary']['f1_micro']['f1@0.25']['f1']:.4f} "
        f"GroundedAgree={selected_trial['summary']['grounded_step']['agreement']:.4f} "
        f"False={selected_trial['summary']['grounded_step']['false']} "
        f"WrongTime={selected_trial['summary']['grounded_step']['wrong_time_hits']}",
        flush=True,
    )

    # 3. Independent Holdout Set Evaluation (19 videos) using packaged 5-seed weights
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    _, annotated_tests = semantic.annotated_videos(backbone, device)
    _, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone

    holdout_items: list[tuple[dict[str, Any], str]] = [
        (v, steps_eval.EXPERIMENT_BY_VIDEO[v["id"]])
        for v in annotated_tests
        if v["id"] in steps_eval.EXPERIMENT_BY_VIDEO
    ] + [(v, "mechanics") for v in pendulum_tests]

    feature_store = FrameFeatureStore(config["feature_set"], args.dino_features).register(
        [v for v, _ in holdout_items],
        require_dino_path=True,
    )

    head_members, _ = served.load_members(served.MODEL_DIR, device)
    base_predictor = temporal.make_v3_dino_baseline(head_members, feature_store, device)
    weights_dir = args.deployed_dir if args.deployed_dir.is_dir() else args.model_dir
    mstcn2_members = cv_m.load_mstcn2_members(weights_dir, config, device)
    print(
        f"[HOLDOUT] Evaluating {len(holdout_items)} videos on {device} "
        f"with {len(mstcn2_members)} MS-TCN++ members from {weights_dir}",
        flush=True,
    )

    holdout_rec_a: list[dict[str, Any]] = []
    holdout_rec_b: list[dict[str, Any]] = []
    holdout_rec_c: list[dict[str, Any]] = []

    for video, exp in holdout_items:
        proto = build_protocol(exp)
        allowed = temporal.allowed_for(exp)
        gt_times = np.asarray(video["times"], dtype=np.float64)
        gt_labels = np.asarray(video["labels"], dtype=np.int64)
        gt_segs = labels_to_segments(gt_labels, gt_times, actions)

        served_times = served.window_times(len(video["rgb"])).astype(np.float64)
        served_video_view = {"rgb": video["rgb"], "times": served_times}
        p_base = base_predictor(served_video_view)
        frames = temporal.window_frames(served_times, len(video["rgb"]))
        p_seg = temporal.segment_probabilities(mstcn2_members, video["rgb"], device, feature_store=feature_store)[frames]
        p_blend = primary_blend * p_seg + (1.0 - primary_blend) * p_base

        # (a) v3+DINOv2 + legacy
        obs_a, st_a = run_served_postprocess(p_base, served_times, allowed, legacy_pp)
        holdout_rec_a.append(
            _evaluate_single_video_record(
                video["id"], exp, proto, gt_labels, gt_times, gt_segs, obs_a, st_a, served_times
            )
        )

        # (b) v3_dino_mstcn2 + mstcn2_calibrated
        obs_b, st_b = run_served_postprocess(p_blend, served_times, allowed, mstcn2_cal_pp)
        holdout_rec_b.append(
            _evaluate_single_video_record(
                video["id"], exp, proto, gt_labels, gt_times, gt_segs, obs_b, st_b, served_times
            )
        )

        # (c) v3_dino_mstcn2 + gated protocol-order Viterbi
        obs_c, st_c = viterbi_protocol_decode(
            p_blend,
            served_times,
            actions,
            proto,
            stay_bonus=sel_params["stay_bonus"],
            order_penalty=sel_params["order_penalty"],
            background_bias=sel_params["background_bias"],
            minimum_confidence=sel_params["minimum_confidence"],
            min_segment_seconds=sel_params["min_segment_seconds"],
            return_states=True,
        )
        holdout_rec_c.append(
            _evaluate_single_video_record(
                video["id"], exp, proto, gt_labels, gt_times, gt_segs, obs_c, st_c, served_times
            )
        )

    summary_a = aggregate_video_evaluations(holdout_rec_a)
    summary_b = aggregate_video_evaluations(holdout_rec_b)
    summary_c = aggregate_video_evaluations(holdout_rec_c)

    report = {
        "selection_sha256": selection_payload["sha256"],
        "weights_dir": str(weights_dir.relative_to(root)),
        "members_loaded": len(mstcn2_members),
        "primary_blend": primary_blend,
        "selected_viterbi_params": sel_params,
        "legacy_postprocess": legacy_pp.as_dict(),
        "mstcn2_calibrated_postprocess": mstcn2_cal_pp.as_dict(),
        "oof_summary": {
            "a_v3_dino_legacy": oof_summary_a,
            "b_mstcn2_calibrated": oof_summary_b,
            "c_mstcn2_viterbi_gated": selected_trial["summary"],
        },
        "holdout_summary": {
            "a_v3_dino_legacy": summary_a,
            "b_mstcn2_calibrated": summary_b,
            "c_mstcn2_viterbi_gated": summary_c,
        },
        "holdout_per_experiment": {
            "a_v3_dino_legacy": _per_experiment_breakdown(holdout_rec_a),
            "b_mstcn2_calibrated": _per_experiment_breakdown(holdout_rec_b),
            "c_mstcn2_viterbi_gated": _per_experiment_breakdown(holdout_rec_c),
        },
        "holdout_per_video": {
            "a_v3_dino_legacy": [_serialize_video_record(r) for r in holdout_rec_a],
            "b_mstcn2_calibrated": [_serialize_video_record(r) for r in holdout_rec_b],
            "c_mstcn2_viterbi_gated": [_serialize_video_record(r) for r in holdout_rec_c],
        },
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }

    report_path = args.model_dir / "tiou_viterbi_gated_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[REPORT] Wrote {report_path} in {report['elapsed_seconds']}s", flush=True)

    print("\n=== HOLDOUT COMPARISON (19 VIDEOS) ===", flush=True)
    header = (
        f"{'Method':38s} | {'WinAcc':>6s} | {'F1@10':>6s} | {'F1@25':>6s} | {'F1@50':>6s} | "
        f"{'Edit':>6s} | {'OldStep':>7s} | {'GrdStep':>7s} | {'False':>5s} | {'WrongT':>6s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for label, s in (
        ("(a) v3+DINOv2 + legacy", summary_a),
        ("(b) v3_dino_mstcn2 + calibrated", summary_b),
        ("(c) v3_dino_mstcn2 + Viterbi (gated)", summary_c),
    ):
        print(
            f"{label:38s} | {s['window_acc']*100:5.2f}% | "
            f"{s['f1_micro']['f1@0.10']['f1']*100:5.2f}% | "
            f"{s['f1_micro']['f1@0.25']['f1']*100:5.2f}% | "
            f"{s['f1_micro']['f1@0.50']['f1']*100:5.2f}% | "
            f"{s['edit_score']*100:5.2f}% | "
            f"{s['legacy_step']['agreement']*100:6.2f}% | "
            f"{s['grounded_step']['agreement']*100:6.2f}% | "
            f"{s['grounded_step']['false']:5d} | "
            f"{s['grounded_step']['wrong_time_hits']:6d}",
            flush=True,
        )


if __name__ == "__main__":
    main()
