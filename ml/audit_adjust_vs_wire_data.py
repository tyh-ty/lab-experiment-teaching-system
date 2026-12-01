"""Audit adjust_instrument vs wire_connect data, modality separability, and Sim-to-Real gap.

Strictly uses ONLY training/dev datasets:
  - Real public electricity: ml/annotations/electricity-public-20261126-merged.json
    and output/electricity-public-20261126-merged/features/
  - Blender 400 simulation: datasets/electricity-b3d-20261123/
    and output/electricity-b3d-20261123/features/

Strictly NEVER inspects or loads any blind-test annotations or features.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

from improve_pendulum_action_model import CONTEXT_FRAMES, CONTEXT_STEP, RGB_FPS, TRAIN_STRIDE
import train_universal_semantic_model as semantic

DEFAULT_REAL_ANNOTATIONS = ROOT / "ml/annotations/electricity-public-20261126-merged.json"
DEFAULT_REAL_FEATURES = ROOT / "output/electricity-public-20261126-merged/features"
DEFAULT_SIM_DIR = ROOT / "datasets/electricity-b3d-20261123"
DEFAULT_SIM_FEATURES = ROOT / "output/electricity-b3d-20261123/features"
DEFAULT_OUTPUT = ROOT / "output/electricity-real13-b3d400-joint-strat65/data_audit_adjust_vs_wire.json"

TARGET_ACTIONS = ("adjust_instrument", "wire_connect")
MODALITIES = ("rgb", "dino", "dinohand", "dino+dinohand", "all")
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def parse_sim_segments(csv_path: Path) -> list[tuple[float, float, str]]:
    valid_actions = set(semantic.ACTIONS)
    segments: list[tuple[float, float, str]] = []
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row_idx, row in enumerate(reader, start=2):
            start_s = float(row["start_s"])
            end_s = float(row["end_s"])
            if not math.isfinite(start_s) or not math.isfinite(end_s) or end_s < start_s:
                raise ValueError(f"Invalid segment [{start_s}, {end_s}] in {csv_path} row {row_idx}")
            label = (row.get("action_label") or "").strip() or (row.get("step_label") or "").strip()
            if label not in valid_actions:
                raise ValueError(f"Invalid label {label!r} in {csv_path} row {row_idx}")
            segments.append((start_s, end_s, label))
    return segments


def build_window_times_and_labels(
    segments: list[tuple[float, float, str]],
    n_frames: int,
    stride: int = TRAIN_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to semantic.segment_video window generation."""
    labels: list[int] = []
    times: list[float] = []
    for start, end, action in segments:
        action_idx = semantic.ACTIONS.index(action)
        for tick in range(round(start * 10) + 11, min(round(end * 10), n_frames * 2)):
            labels.append(action_idx)
            times.append(tick / 10.0)
    return (
        np.asarray(times[::stride], dtype=np.float64),
        np.asarray(labels[::stride], dtype=np.int64),
    )


def load_video_record(
    video_id: str,
    segments: list[tuple[float, float, str]],
    features_dir: Path,
    stride: int = TRAIN_STRIDE,
) -> dict[str, Any]:
    rgb_path = features_dir / "rgb" / f"{video_id}.npy"
    dino_path = features_dir / "dino" / f"{video_id}.npz"
    if not rgb_path.is_file():
        raise FileNotFoundError(f"Missing RGB feature file: {rgb_path}")
    if not dino_path.is_file():
        raise FileNotFoundError(f"Missing DINO feature file: {dino_path}")

    rgb = np.asarray(np.load(rgb_path), dtype=np.float32)
    with np.load(dino_path, allow_pickle=False) as data:
        dino_global = np.asarray(data["global"], dtype=np.float32)
        dino_hand = np.asarray(data["hand"], dtype=np.float32)
        present = np.asarray(data["present"], dtype=bool)

    if not (len(rgb) == len(dino_global) == len(dino_hand) == len(present)):
        raise ValueError(
            f"Frame count mismatch for {video_id}: rgb={len(rgb)}, "
            f"global={len(dino_global)}, hand={len(dino_hand)}, present={len(present)}"
        )

    times, labels = build_window_times_and_labels(segments, len(rgb), stride=stride)
    return {
        "id": video_id,
        "segments": segments,
        "n_frames": len(rgb),
        "times": times,
        "labels": labels,
        "rgb": rgb,
        "dino_global": dino_global,
        "dino_hand": dino_hand,
        "present": present,
    }


def load_real_dataset(
    annotations_path: Path,
    features_dir: Path,
    stride: int = TRAIN_STRIDE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if "blind-test" in str(annotations_path).lower():
        raise ValueError("Refusing to load blind-test annotations.")
    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    holdout_ids = {Path(item).name for item in ann.get("holdout", [])}
    train_videos: list[dict[str, Any]] = []
    suite_b_videos: list[dict[str, Any]] = []
    for rel_key, raw_segments in ann["videos"].items():
        vid = Path(rel_key).name
        segments = [(float(s), float(e), str(lbl)) for s, e, lbl in raw_segments]
        rec = load_video_record(vid, segments, features_dir, stride=stride)
        if vid in holdout_ids or rel_key in holdout_ids:
            suite_b_videos.append(rec)
        else:
            train_videos.append(rec)
    return train_videos, suite_b_videos


def load_sim_dataset(
    sim_dir: Path,
    sim_features_dir: Path,
    stride: int = TRAIN_STRIDE,
    prefix: str = "elec_b3d",
) -> list[dict[str, Any]]:
    sim_videos: list[dict[str, Any]] = []
    for entry in sorted(sim_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or not entry.name.startswith(prefix):
            continue
        info_path = entry / "info.json"
        segments_csv = entry / "action_segments.csv"
        frames_dir = entry / "frames_5fps"
        if not info_path.is_file() or info_path.stat().st_size == 0:
            continue
        if not segments_csv.is_file() or not frames_dir.is_dir():
            continue
        segments = parse_sim_segments(segments_csv)
        rec = load_video_record(entry.name, segments, sim_features_dir, stride=stride)
        sim_videos.append(rec)
    return sim_videos


def pool_window_features(
    frames_feat: np.ndarray,
    times: np.ndarray,
    *,
    center: bool = True,
    present: np.ndarray | None = None,
) -> np.ndarray:
    """Exact match to semantic.window_inputs (rgb/dino) and hand.hand_inputs (dinohand)."""
    n_frames = len(frames_feat)
    if present is None:
        arr = frames_feat - frames_feat.mean(0, keepdims=True) if center else frames_feat
        ends = np.minimum((times * RGB_FPS).astype(np.int64), n_frames - 1)
        chosen = np.maximum(0, ends[:, None] - CONTEXT_STEP * np.arange(CONTEXT_FRAMES - 1, -1, -1))
        ctx = arr[chosen]
        return np.concatenate([ctx.mean(1), ctx[:, -1], ctx[:, -1] - ctx[:, 0]], axis=1).astype(np.float32)

    if center:
        arr = np.zeros_like(frames_feat, dtype=np.float32)
        if present.any():
            arr[present] = frames_feat[present] - frames_feat[present].mean(0, keepdims=True)
    else:
        arr = np.zeros_like(frames_feat, dtype=np.float32)
        if present.any():
            arr[present] = frames_feat[present]
    ends = np.minimum((times * RGB_FPS).astype(np.int64), n_frames - 1)
    chosen = np.maximum(0, ends[:, None] - CONTEXT_STEP * np.arange(CONTEXT_FRAMES - 1, -1, -1))
    ctx = arr[chosen]
    seen = present[chosen].mean(1, keepdims=True).astype(np.float32)
    return np.concatenate([ctx.mean(1), ctx[:, -1], ctx[:, -1] - ctx[:, 0], seen], axis=1).astype(np.float32)


def extract_binary_window_features(
    videos: list[dict[str, Any]],
    *,
    center: bool = True,
) -> dict[str, Any]:
    """Extract window-level embeddings for adjust_instrument (y=1) vs wire_connect (y=0)."""
    adj_idx = semantic.ACTIONS.index("adjust_instrument")
    wire_idx = semantic.ACTIONS.index("wire_connect")

    rgb_list, dino_list, hand_list = [], [], []
    y_list, vid_list, seen_list = [], [], []

    for v in videos:
        mask = (v["labels"] == adj_idx) | (v["labels"] == wire_idx)
        if not mask.any():
            continue
        t = v["times"][mask]
        y = (v["labels"][mask] == adj_idx).astype(np.int64)
        rgb_feat = pool_window_features(v["rgb"], t, center=center, present=None)
        dino_feat = pool_window_features(v["dino_global"], t, center=center, present=None)
        hand_feat = pool_window_features(v["dino_hand"], t, center=center, present=v["present"])

        rgb_list.append(rgb_feat)
        dino_list.append(dino_feat)
        hand_list.append(hand_feat)
        y_list.append(y)
        vid_list.append(np.full(len(y), v["id"], dtype=object))
        seen_list.append(hand_feat[:, -1])

    rgb_all = np.concatenate(rgb_list, axis=0)
    dino_all = np.concatenate(dino_list, axis=0)
    hand_all = np.concatenate(hand_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    vids_all = np.concatenate(vid_list, axis=0)
    seen_all = np.concatenate(seen_list, axis=0)

    return {
        "rgb": rgb_all,
        "dino": dino_all,
        "dinohand": hand_all,
        "y": y_all,
        "video_ids": vids_all,
        "seen": seen_all,
    }


def get_modality_matrix(bundle: dict[str, Any], modality: str) -> np.ndarray:
    if modality == "rgb":
        return bundle["rgb"]
    if modality == "dino":
        return bundle["dino"]
    if modality == "dinohand":
        return bundle["dinohand"]
    if modality == "dino+dinohand":
        return np.concatenate([bundle["dino"], bundle["dinohand"]], axis=1)
    if modality == "all":
        return np.concatenate([bundle["rgb"], bundle["dino"], bundle["dinohand"]], axis=1)
    raise ValueError(f"Unknown modality: {modality}")


# ---------------------------------------------------------------------------
# Part 1: Duration & Transition Audit
# ---------------------------------------------------------------------------


def summarize_split_durations(videos: list[dict[str, Any]]) -> dict[str, Any]:
    bg_idx = semantic.ACTIONS.index("background")
    total_windows = sum(len(v["labels"]) for v in videos)
    total_fg_windows = sum(int((v["labels"] != bg_idx).sum()) for v in videos)
    total_seconds = 0.0
    total_fg_seconds = 0.0
    seg_durations: dict[str, list[float]] = {a: [] for a in TARGET_ACTIONS}
    videos_with_action: dict[str, int] = {a: 0 for a in TARGET_ACTIONS}
    action_windows: dict[str, int] = {a: 0 for a in TARGET_ACTIONS}
    action_present_rates: dict[str, list[float]] = {a: [] for a in TARGET_ACTIONS}

    for v in videos:
        seen_actions = set()
        for start, end, lbl in v["segments"]:
            dur = max(0.0, float(end) - float(start))
            total_seconds += dur
            if lbl != "background":
                total_fg_seconds += dur
            if lbl in seg_durations:
                seg_durations[lbl].append(dur)
                seen_actions.add(lbl)
        for a in seen_actions:
            videos_with_action[a] += 1

        for a in TARGET_ACTIONS:
            a_idx = semantic.ACTIONS.index(a)
            mask = v["labels"] == a_idx
            action_windows[a] += int(mask.sum())
            if mask.any():
                ends = np.minimum((v["times"][mask] * RGB_FPS).astype(np.int64), v["n_frames"] - 1)
                action_present_rates[a].extend(v["present"][ends].astype(np.float32).tolist())

    actions_summary: dict[str, Any] = {}
    for a in TARGET_ACTIONS:
        durs = np.asarray(seg_durations[a], dtype=np.float64)
        total_a_s = float(durs.sum()) if len(durs) else 0.0
        q_dict = (
            {
                "p10": float(np.quantile(durs, 0.10)),
                "p25": float(np.quantile(durs, 0.25)),
                "median": float(np.quantile(durs, 0.50)),
                "p75": float(np.quantile(durs, 0.75)),
                "p90": float(np.quantile(durs, 0.90)),
                "min": float(durs.min()),
                "mean": float(durs.mean()),
                "max": float(durs.max()),
            }
            if len(durs)
            else None
        )
        pres = np.asarray(action_present_rates[a], dtype=np.float64)
        actions_summary[a] = {
            "videos_containing": videos_with_action[a],
            "total_segments": int(len(durs)),
            "total_seconds": round(total_a_s, 3),
            "share_of_total_seconds": round(total_a_s / total_seconds, 6) if total_seconds > 0 else 0.0,
            "share_of_fg_seconds": round(total_a_s / total_fg_seconds, 6) if total_fg_seconds > 0 else 0.0,
            "labeled_windows": int(action_windows[a]),
            "share_of_labeled_windows": round(action_windows[a] / total_windows, 6) if total_windows > 0 else 0.0,
            "share_of_fg_windows": round(action_windows[a] / total_fg_windows, 6) if total_fg_windows > 0 else 0.0,
            "duration_quantiles_s": {k: round(val, 3) for k, val in q_dict.items()} if q_dict else None,
            "hand_present_rate_at_window_end": round(float(pres.mean()), 4) if len(pres) else None,
        }

    return {
        "num_videos": len(videos),
        "total_seconds": round(total_seconds, 3),
        "total_fg_seconds": round(total_fg_seconds, 3),
        "total_labeled_windows": int(total_windows),
        "total_fg_windows": int(total_fg_windows),
        "actions": actions_summary,
    }


def summarize_transitions(videos: list[dict[str, Any]], target: str = "adjust_instrument") -> dict[str, Any]:
    raw_prev = Counter()
    raw_next = Counter()
    raw_triplets = Counter()

    fg_prev = Counter()
    fg_next = Counter()
    fg_triplets = Counter()

    total_occurrences = 0
    for v in videos:
        # Merge consecutive identical labels if any
        raw_seq: list[str] = []
        for _, _, lbl in v["segments"]:
            if not raw_seq or raw_seq[-1] != lbl:
                raw_seq.append(lbl)
        fg_seq = [lbl for lbl in raw_seq if lbl != "background"]

        for i, lbl in enumerate(raw_seq):
            if lbl == target:
                total_occurrences += 1
                p = raw_seq[i - 1] if i > 0 else "<START>"
                n = raw_seq[i + 1] if i + 1 < len(raw_seq) else "<END>"
                raw_prev[p] += 1
                raw_next[n] += 1
                raw_triplets[f"{p} -> {target} -> {n}"] += 1

        for i, lbl in enumerate(fg_seq):
            if lbl == target:
                p = fg_seq[i - 1] if i > 0 else "<START>"
                n = fg_seq[i + 1] if i + 1 < len(fg_seq) else "<END>"
                fg_prev[p] += 1
                fg_next[n] += 1
                fg_triplets[f"{p} -> {target} -> {n}"] += 1

    def fmt_counter(c: Counter, top_k: int = 10) -> list[dict[str, Any]]:
        denom = max(1, sum(c.values()))
        return [
            {"label": k, "count": int(cnt), "share": round(cnt / denom, 4)}
            for k, cnt in c.most_common(top_k)
        ]

    wire_interleave_raw = raw_triplets.get(f"wire_connect -> {target} -> wire_connect", 0)
    wire_interleave_fg = fg_triplets.get(f"wire_connect -> {target} -> wire_connect", 0)

    return {
        "target_action": target,
        "total_merged_occurrences": int(total_occurrences),
        "raw_transitions": {
            "top_preceding": fmt_counter(raw_prev),
            "top_succeeding": fmt_counter(raw_next),
            "top_triplets": fmt_counter(raw_triplets, top_k=10),
            "wire_adjust_wire_count": int(wire_interleave_raw),
            "wire_adjust_wire_share": round(wire_interleave_raw / max(1, total_occurrences), 4),
        },
        "foreground_only_transitions": {
            "top_preceding": fmt_counter(fg_prev),
            "top_succeeding": fmt_counter(fg_next),
            "top_triplets": fmt_counter(fg_triplets, top_k=10),
            "wire_adjust_wire_count": int(wire_interleave_fg),
            "wire_adjust_wire_share": round(wire_interleave_fg / max(1, total_occurrences), 4),
        },
    }


# ---------------------------------------------------------------------------
# Part 2: Binary L2 Logistic Regression Linear Probe & Metrics
# ---------------------------------------------------------------------------


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    bal_acc = 0.5 * (tpr + tnr)
    prec_adj = tp / max(1, tp + fp)
    rec_adj = tpr
    f1_adj = (2 * prec_adj * rec_adj / (prec_adj + rec_adj)) if (prec_adj + rec_adj) > 0 else 0.0

    prec_wire = tn / max(1, tn + fn)
    rec_wire = tnr
    f1_wire = (2 * prec_wire * rec_wire / (prec_wire + rec_wire)) if (prec_wire + rec_wire) > 0 else 0.0

    auc = compute_roc_auc(y_true, y_prob)
    return {
        "auc": round(auc, 4) if math.isfinite(auc) else None,
        "balanced_accuracy": round(bal_acc, 4),
        "adjust_f1": round(f1_adj, 4),
        "adjust_precision": round(prec_adj, 4),
        "adjust_recall": round(rec_adj, 4),
        "wire_f1": round(f1_wire, 4),
        "wire_recall": round(rec_wire, 4),
        "n_adjust": int(tp + fn),
        "n_wire": int(tn + fp),
        "pred_adjust_rate": round(float(y_pred.mean()), 4),
    }


def fit_predict_logreg_l2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    *,
    c_reg: float = 0.01,
    device: torch.device,
    max_iter: int = 80,
) -> np.ndarray:
    """Balanced-weight L2-regularized binary logistic regression solved with L-BFGS."""
    mean = x_train.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    std = (x_train.std(axis=0, keepdims=True, dtype=np.float64) + 1e-6).astype(np.float32)

    xt = torch.from_numpy((x_train - mean) / std).to(device=device, dtype=torch.float32)
    yt = torch.from_numpy(y_train.astype(np.float32)).to(device=device)
    xe = torch.from_numpy((x_eval - mean) / std).to(device=device, dtype=torch.float32)

    n_samples, dim = xt.shape
    n_pos = float((y_train == 1).sum())
    n_neg = float((y_train == 0).sum())
    w_pos = n_samples / max(1.0, 2.0 * n_pos)
    w_neg = n_samples / max(1.0, 2.0 * n_neg)
    sample_w = torch.where(yt > 0.5, torch.tensor(w_pos, device=device), torch.tensor(w_neg, device=device))

    # Optimize average weighted BCE + (0.5 / (C * N)) * ||w||^2
    # (equivalent to sklearn LogisticRegression(C=c_reg, class_weight='balanced'))
    reg_coeff = 0.5 / (float(c_reg) * float(n_samples))

    w = torch.zeros(dim, device=device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, device=device, dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [w, b],
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        tolerance_grad=1e-6,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        logits = xt @ w + b
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, yt, reduction="none")
        loss = (bce * sample_w).mean() + reg_coeff * (w @ w)
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.inference_mode():
        probs = torch.sigmoid(xe @ w + b).cpu().numpy()
    return probs


def build_video_disjoint_folds(
    video_ids: np.ndarray,
    y: np.ndarray,
    n_folds: int = 3,
) -> list[list[str]]:
    """Deterministic video-disjoint folds balanced by adjust_instrument window count."""
    unique_vids = sorted(set(video_ids.tolist()))
    stats = []
    for vid in unique_vids:
        mask = video_ids == vid
        n_adj = int((y[mask] == 1).sum())
        n_wire = int((y[mask] == 0).sum())
        stats.append((vid, n_adj, n_wire))
    # Sort descending by adjust count, then wire count, then id for balanced snake assignment
    stats.sort(key=lambda item: (-item[1], -item[2], item[0]))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    fold_adj = [0] * n_folds
    fold_tot = [0] * n_folds
    for vid, n_adj, n_wire in stats:
        # Assign to fold with smallest adjust count, breaking ties by total windows
        best_fold = min(range(n_folds), key=lambda f: (fold_adj[f], fold_tot[f], f))
        folds[best_fold].append(vid)
        fold_adj[best_fold] += n_adj
        fold_tot[best_fold] += n_adj + n_wire
    return [sorted(f) for f in folds]


def run_cv_probes(
    real_bundle: dict[str, Any],
    folds: list[list[str]],
    *,
    c_reg: float,
    device: torch.device,
) -> dict[str, Any]:
    y = real_bundle["y"]
    vids = real_bundle["video_ids"]
    results: dict[str, Any] = {}
    for mod in MODALITIES:
        x_all = get_modality_matrix(real_bundle, mod)
        oof_probs = np.zeros(len(y), dtype=np.float64)
        fold_metrics = []
        for fold_idx, val_vids in enumerate(folds):
            val_set = set(val_vids)
            val_mask = np.isin(vids, list(val_set))
            train_mask = ~val_mask
            probs = fit_predict_logreg_l2(
                x_all[train_mask],
                y[train_mask],
                x_all[val_mask],
                c_reg=c_reg,
                device=device,
            )
            oof_probs[val_mask] = probs
            m = compute_binary_metrics(y[val_mask], probs)
            m["fold"] = fold_idx
            m["val_videos"] = val_vids
            fold_metrics.append(m)

        pooled = compute_binary_metrics(y, oof_probs)
        mean_fold = {
            key: round(float(np.nanmean([fm[key] for fm in fold_metrics if fm[key] is not None])), 4)
            for key in ("auc", "balanced_accuracy", "adjust_f1", "adjust_precision", "adjust_recall")
        }
        std_fold = {
            key: round(float(np.nanstd([fm[key] for fm in fold_metrics if fm[key] is not None])), 4)
            for key in ("auc", "balanced_accuracy", "adjust_f1")
        }
        results[mod] = {
            "feature_dim": int(x_all.shape[1]),
            "pooled_oof": pooled,
            "fold_mean": mean_fold,
            "fold_std": std_fold,
            "per_fold": fold_metrics,
        }
    return results


def run_cross_domain_probes(
    real_bundle: dict[str, Any],
    sim_bundle: dict[str, Any],
    *,
    c_reg: float,
    device: torch.device,
) -> dict[str, Any]:
    sim_to_real: dict[str, Any] = {}
    real_to_sim: dict[str, Any] = {}
    for mod in MODALITIES:
        x_real = get_modality_matrix(real_bundle, mod)
        y_real = real_bundle["y"]
        x_sim = get_modality_matrix(sim_bundle, mod)
        y_sim = sim_bundle["y"]

        probs_s2r = fit_predict_logreg_l2(x_sim, y_sim, x_real, c_reg=c_reg, device=device)
        probs_r2s = fit_predict_logreg_l2(x_real, y_real, x_sim, c_reg=c_reg, device=device)

        sim_to_real[mod] = {
            "feature_dim": int(x_real.shape[1]),
            **compute_binary_metrics(y_real, probs_s2r),
        }
        real_to_sim[mod] = {
            "feature_dim": int(x_real.shape[1]),
            **compute_binary_metrics(y_sim, probs_r2s),
        }
    return {"sim400_to_real13": sim_to_real, "real13_to_sim400": real_to_sim}


# ---------------------------------------------------------------------------
# Part 3: Centroid / Cosine Similarity Check
# ---------------------------------------------------------------------------


def _unit_centroid(x: np.ndarray) -> np.ndarray:
    c = x.mean(axis=0, dtype=np.float64)
    norm = float(np.linalg.norm(c))
    if norm < 1e-12:
        return np.zeros_like(c)
    return c / norm


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def compute_centroid_similarities(
    real_bundle: dict[str, Any],
    sim_bundle: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    y_real = real_bundle["y"]
    y_sim = sim_bundle["y"]

    for mod in MODALITIES:
        xr = get_modality_matrix(real_bundle, mod)
        xs = get_modality_matrix(sim_bundle, mod)

        c_r_adj = _unit_centroid(xr[y_real == 1])
        c_r_wire = _unit_centroid(xr[y_real == 0])
        c_s_adj = _unit_centroid(xs[y_sim == 1])
        c_s_wire = _unit_centroid(xs[y_sim == 0])

        sim_adj_to_real_adj = _cos(c_s_adj, c_r_adj)
        sim_adj_to_real_wire = _cos(c_s_adj, c_r_wire)
        sim_wire_to_real_wire = _cos(c_s_wire, c_r_wire)
        sim_wire_to_real_adj = _cos(c_s_wire, c_r_adj)
        real_adj_to_real_wire = _cos(c_r_adj, c_r_wire)
        sim_adj_to_sim_wire = _cos(c_s_adj, c_s_wire)

        out[mod] = {
            "real_adjust_vs_real_wire": round(real_adj_to_real_wire, 4),
            "sim_adjust_vs_real_adjust": round(sim_adj_to_real_adj, 4),
            "sim_adjust_vs_real_wire": round(sim_adj_to_real_wire, 4),
            "sim_wire_vs_real_wire": round(sim_wire_to_real_wire, 4),
            "sim_wire_vs_real_adjust": round(sim_wire_to_real_adj, 4),
            "sim_adjust_vs_sim_wire": round(sim_adj_to_sim_wire, 4),
            "sim_adjust_margin_over_real_wire": round(sim_adj_to_real_adj - sim_adj_to_real_wire, 4),
            "sim_adjust_closer_to_real_wire": bool(sim_adj_to_real_wire > sim_adj_to_real_adj),
        }
    return out


# ---------------------------------------------------------------------------
# Pretty Printing & Main
# ---------------------------------------------------------------------------


def print_summary(report: dict[str, Any]) -> None:
    print("=" * 92)
    print("DATA AUDIT: adjust_instrument vs wire_connect (Real13 / SuiteB / Sim400)")
    print("=" * 92)

    print("\n[1] DURATION & WINDOW SHARE AUDIT")
    header = f"{'Split':<14} {'Action':<18} {'Vids':>5} {'Segs':>5} {'Sec':>8} {'Win%':>7} {'p10':>6} {'p25':>6} {'Med':>6} {'p75':>6} {'p90':>6} {'Hand%':>6}"
    print(header)
    print("-" * len(header))
    for split_name in ("real_train13", "real_suite_b", "sim400"):
        sp = report["duration_audit"][split_name]
        for act in TARGET_ACTIONS:
            a = sp["actions"][act]
            q = a["duration_quantiles_s"] or {}
            hp = a["hand_present_rate_at_window_end"]
            hp_str = f"{hp * 100:5.1f}%" if hp is not None else "   n/a"
            print(
                f"{split_name:<14} {act:<18} {a['videos_containing']:>2}/{sp['num_videos']:<2} "
                f"{a['total_segments']:>5} {a['total_seconds']:>8.1f} "
                f"{a['share_of_labeled_windows'] * 100:>6.2f}% "
                f"{q.get('p10', 0):>6.1f} {q.get('p25', 0):>6.1f} {q.get('median', 0):>6.1f} "
                f"{q.get('p75', 0):>6.1f} {q.get('p90', 0):>6.1f} {hp_str:>6}"
            )

    print("\n[1b] TRANSITIONS AROUND adjust_instrument (Foreground-Only, ignoring background gaps)")
    for split_name in ("real_train13", "real_all15", "sim400"):
        tr = report["transition_audit"][split_name]
        fg = tr["foreground_only_transitions"]
        top_p = ", ".join(f"{x['label']}:{x['count']}({x['share']*100:.0f}%)" for x in fg["top_preceding"][:4])
        top_n = ", ".join(f"{x['label']}:{x['count']}({x['share']*100:.0f}%)" for x in fg["top_succeeding"][:4])
        print(
            f"  {split_name:<13} (n={tr['total_merged_occurrences']:>3}) | "
            f"wire->adj->wire: {fg['wire_adjust_wire_count']:>2} ({fg['wire_adjust_wire_share']*100:4.1f}%)"
        )
        print(f"    Prev: {top_p}")
        print(f"    Next: {top_n}")

    c_primary = report["config"]["primary_c"]
    print(f"\n[2] LINEAR PROBE SEPARABILITY (L2 LogReg, C={c_primary}, balanced class weights)")
    p_hdr = (
        f"{'Modality':<14} {'Dim':>6} | "
        f"{'R13-CV AUC':>10} {'BalAcc':>7} {'AdjF1':>7} | "
        f"{'Sim->Real AUC':>13} {'BalAcc':>7} {'AdjF1':>7} | "
        f"{'Real->Sim AUC':>13} {'BalAcc':>7} {'AdjF1':>7}"
    )
    print(p_hdr)
    print("-" * len(p_hdr))
    cv = report["linear_probe"]["real13_3fold_cv"]
    s2r = report["linear_probe"]["cross_domain"]["sim400_to_real13"]
    r2s = report["linear_probe"]["cross_domain"]["real13_to_sim400"]
    for mod in MODALITIES:
        m_cv = cv[mod]["pooled_oof"]
        m_s2r = s2r[mod]
        m_r2s = r2s[mod]
        print(
            f"{mod:<14} {cv[mod]['feature_dim']:>6} | "
            f"{m_cv['auc']:>10.4f} {m_cv['balanced_accuracy']:>7.4f} {m_cv['adjust_f1']:>7.4f} | "
            f"{m_s2r['auc']:>13.4f} {m_s2r['balanced_accuracy']:>7.4f} {m_s2r['adjust_f1']:>7.4f} | "
            f"{m_r2s['auc']:>13.4f} {m_r2s['balanced_accuracy']:>7.4f} {m_r2s['adjust_f1']:>7.4f}"
        )

    print("\n[3] CENTROID COSINE SIMILARITY (Model-Input Video-Centered Window Features)")
    c_hdr = (
        f"{'Modality':<14} | {'R_adj vs R_wire':>15} | {'S_adj vs R_adj':>14} | "
        f"{'S_adj vs R_wire':>15} | {'S_wire vs R_wire':>16} | {'Margin(R_adj-R_wire)':>20}"
    )
    print(c_hdr)
    print("-" * len(c_hdr))
    for mod in MODALITIES:
        cs = report["centroid_cosine_similarity"]["centered_window_features"][mod]
        flag = " <-- MISMATCH!" if cs["sim_adjust_closer_to_real_wire"] else ""
        print(
            f"{mod:<14} | {cs['real_adjust_vs_real_wire']:>15.4f} | {cs['sim_adjust_vs_real_adjust']:>14.4f} | "
            f"{cs['sim_adjust_vs_real_wire']:>15.4f} | {cs['sim_wire_vs_real_wire']:>16.4f} | "
            f"{cs['sim_adjust_margin_over_real_wire']:>+20.4f}{flag}"
        )

    print("\n[3b] CENTROID COSINE SIMILARITY (Uncentered Raw Window Features)")
    print(c_hdr)
    print("-" * len(c_hdr))
    for mod in MODALITIES:
        cs = report["centroid_cosine_similarity"]["uncentered_window_features"][mod]
        flag = " <-- MISMATCH!" if cs["sim_adjust_closer_to_real_wire"] else ""
        print(
            f"{mod:<14} | {cs['real_adjust_vs_real_wire']:>15.4f} | {cs['sim_adjust_vs_real_adjust']:>14.4f} | "
            f"{cs['sim_adjust_vs_real_wire']:>15.4f} | {cs['sim_wire_vs_real_wire']:>16.4f} | "
            f"{cs['sim_adjust_margin_over_real_wire']:>+20.4f}{flag}"
        )
    print("=" * 92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit adjust_instrument vs wire_connect across Real13, SuiteB, and Sim400.")
    parser.add_argument("--real-annotations", type=Path, default=DEFAULT_REAL_ANNOTATIONS)
    parser.add_argument("--real-features", type=Path, default=DEFAULT_REAL_FEATURES)
    parser.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument("--sim-features", type=Path, default=DEFAULT_SIM_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--c-reg", type=float, default=0.01)
    args = parser.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_train13, real_suite_b = load_real_dataset(args.real_annotations, args.real_features, stride=TRAIN_STRIDE)
    sim400 = load_sim_dataset(args.sim_dir, args.sim_features, stride=TRAIN_STRIDE)

    # 1. Duration & Transition Audit
    duration_audit = {
        "real_train13": summarize_split_durations(real_train13),
        "real_suite_b": summarize_split_durations(real_suite_b),
        "sim400": summarize_split_durations(sim400),
    }
    transition_audit = {
        "real_train13": summarize_transitions(real_train13, "adjust_instrument"),
        "real_suite_b": summarize_transitions(real_suite_b, "adjust_instrument"),
        "real_all15": summarize_transitions(real_train13 + real_suite_b, "adjust_instrument"),
        "sim400": summarize_transitions(sim400, "adjust_instrument"),
    }

    # 2. Window Feature Extraction (Centered & Uncentered)
    real13_centered = extract_binary_window_features(real_train13, center=True)
    sim400_centered = extract_binary_window_features(sim400, center=True)
    real13_uncentered = extract_binary_window_features(real_train13, center=False)
    sim400_uncentered = extract_binary_window_features(sim400, center=False)

    folds = build_video_disjoint_folds(real13_centered["video_ids"], real13_centered["y"], n_folds=3)
    fold_summary = []
    for idx, vids in enumerate(folds):
        mask = np.isin(real13_centered["video_ids"], vids)
        fold_summary.append(
            {
                "fold": idx,
                "videos": vids,
                "n_adjust_windows": int((real13_centered["y"][mask] == 1).sum()),
                "n_wire_windows": int((real13_centered["y"][mask] == 0).sum()),
            }
        )

    cv_results = run_cv_probes(real13_centered, folds, c_reg=args.c_reg, device=device)
    cross_domain_results = run_cross_domain_probes(real13_centered, sim400_centered, c_reg=args.c_reg, device=device)

    # Quick C-sensitivity check on "all" and "dino" to verify stability
    c_sensitivity: dict[str, Any] = {}
    for c_val in (0.001, 0.01, 0.1):
        cv_c = run_cv_probes(real13_centered, folds, c_reg=c_val, device=device)
        cd_c = run_cross_domain_probes(real13_centered, sim400_centered, c_reg=c_val, device=device)
        c_sensitivity[str(c_val)] = {
            mod: {
                "real13_cv_auc": cv_c[mod]["pooled_oof"]["auc"],
                "real13_cv_adjust_f1": cv_c[mod]["pooled_oof"]["adjust_f1"],
                "sim_to_real_auc": cd_c["sim400_to_real13"][mod]["auc"],
                "sim_to_real_adjust_f1": cd_c["sim400_to_real13"][mod]["adjust_f1"],
            }
            for mod in MODALITIES
        }

    # 3. Centroid Cosine Similarity
    centroid_sim = {
        "centered_window_features": compute_centroid_similarities(real13_centered, sim400_centered),
        "uncentered_window_features": compute_centroid_similarities(real13_uncentered, sim400_uncentered),
    }

    report: dict[str, Any] = {
        "config": {
            "real_annotations": str(args.real_annotations),
            "real_features": str(args.real_features),
            "sim_dir": str(args.sim_dir),
            "sim_features": str(args.sim_features),
            "window_stride_10hz": TRAIN_STRIDE,
            "context_frames": CONTEXT_FRAMES,
            "context_step_5fps": CONTEXT_STEP,
            "primary_c": args.c_reg,
            "device": str(device),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
        "datasets": {
            "real_train13_videos": [v["id"] for v in real_train13],
            "real_suite_b_videos": [v["id"] for v in real_suite_b],
            "sim400_count": len(sim400),
            "real13_binary_windows": {
                "adjust_instrument": int((real13_centered["y"] == 1).sum()),
                "wire_connect": int((real13_centered["y"] == 0).sum()),
            },
            "sim400_binary_windows": {
                "adjust_instrument": int((sim400_centered["y"] == 1).sum()),
                "wire_connect": int((sim400_centered["y"] == 0).sum()),
            },
            "real13_cv_folds": fold_summary,
        },
        "duration_audit": duration_audit,
        "transition_audit": transition_audit,
        "linear_probe": {
            "real13_3fold_cv": cv_results,
            "cross_domain": cross_domain_results,
            "c_sensitivity": c_sensitivity,
        },
        "centroid_cosine_similarity": centroid_sim,
    }

    write_json_atomic(args.output, report)
    print_summary(report)
    print(f"Saved JSON report to: {args.output} ({report['config']['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
