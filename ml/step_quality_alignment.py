"""FineDiving-style substage decomposition & temporal feature alignment for pendulum steps.

Pure NumPy implementation (zero extra runtime dependencies). Given per-frame DINOv2
global (1536-d) and hand (768-d) features plus hand-presence flags, each recognized
pendulum step segment is uniformly resampled to L=24 frames (3 substages x 8 frames),
L2-normalized, and aligned against a compact training-only exemplar bank using
Sakoe-Chiba banded DTW on a hand-aware weighted cosine distance matrix.

Outputs non-scoring diagnostic hints for teacher review; never alters automatic scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "ml/benchmarks/simple-pendulum-model1-training-v4-round11.json"
DEFAULT_FEATURES_DIR = ROOT / "output/dinov2-20261102/features"
DEFAULT_EXEMPLAR_BANK = ROOT / "backend/models/pendulum-round5/step-exemplars-v1.npz"

FRAME_FPS = 5.0
RESAMPLE_LENGTH = 24
NUM_SUBSTAGES = 3
SUBSTAGE_FRAMES = RESAMPLE_LENGTH // NUM_SUBSTAGES  # 8
DEFAULT_BAND = 6
GLOBAL_WEIGHT = 0.7
HAND_WEIGHT = 0.3
TOP_K_EXEMPLARS = 2
MIN_SEGMENT_FRAMES = 3
MIN_EXEMPLAR_FRAMES = 5
DEFAULT_MAX_EXEMPLARS_PER_ACTION = 3

LEVEL_HIGH_THRESHOLD = 0.40
LEVEL_MEDIUM_THRESHOLD = 0.28

PENDULUM_ACTIONS: tuple[str, ...] = (
    "measure_length",
    "measure_diameter",
    "release_timing",
    "observe_timing",
    "write_record",
)

ACTION_TO_MECHANICS_STEP_ID: dict[str, str] = {
    "measure_length": "length",
    "measure_diameter": "diameter",
    "release_timing": "release",
    "observe_timing": "observe",
    "write_record": "record",
}

MECHANICS_STEP_ID_TO_ACTION: dict[str, str] = {
    step_id: action for action, step_id in ACTION_TO_MECHANICS_STEP_ID.items()
}

STEP_SUBSTAGE_NAMES: dict[str, tuple[str, str, str]] = {
    "measure_length": ("对准起止点", "拉直贴尺测长", "读数确认"),
    "measure_diameter": ("卡尺就位夹球", "卡紧对准读数", "撤离收尺"),
    "release_timing": ("拉开小角度", "静止释放摆球", "同步按表起计"),
    "observe_timing": ("稳定摆动观察", "连续周期计数", "停表结束计时"),
    "write_record": ("核对仪表读数", "书写记录数据", "整理收尾"),
}

PENDULUM_STEP_TO_ACTION: dict[str, str] = {
    "测量摆长": "measure_length",
    "读取摆长": "measure_length",
    "测量摆线长度": "measure_length",
    "测量摆球直径": "measure_diameter",
    "释放摆球": "release_timing",
    "测量周期": "observe_timing",
    "读取结果并收尾": "write_record",
    "记录摆线长度": "write_record",
    "记录摆球直径": "write_record",
}


# ------------------------------------------------------------------ core math


def _sanitize_2d(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 1:
        out = out[None, :]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _l2_normalize(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    clean = _sanitize_2d(arr)
    norms = np.linalg.norm(clean, axis=-1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    return np.where(norms > eps, clean / safe, 0.0).astype(np.float32, copy=False)


def resample_step_features(
    global_features: np.ndarray,
    hand_features: np.ndarray | None = None,
    hand_present: np.ndarray | None = None,
    target_len: int = RESAMPLE_LENGTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly resample a variable-length step sequence to L frames and L2-normalize."""
    g = _sanitize_2d(global_features)
    n_frames = g.shape[0]
    if n_frames == 0:
        dg = g.shape[1] if g.ndim == 2 else 0
        dh = hand_features.shape[1] if (hand_features is not None and np.ndim(hand_features) == 2) else 0
        return (
            np.zeros((target_len, dg), dtype=np.float32),
            np.zeros((target_len, dh), dtype=np.float32),
            np.zeros((target_len,), dtype=bool),
        )

    if hand_features is None:
        h = np.zeros((n_frames, 1), dtype=np.float32)
        p = np.zeros((n_frames,), dtype=bool)
    else:
        h = _sanitize_2d(hand_features)
        if h.shape[0] != n_frames:
            raise ValueError(f"hand_features length {h.shape[0]} != global_features length {n_frames}")
        if hand_present is None:
            p = np.linalg.norm(h, axis=-1) > 1e-6
        else:
            p = np.asarray(hand_present, dtype=bool).reshape(-1)
            if p.shape[0] != n_frames:
                raise ValueError(f"hand_present length {p.shape[0]} != global_features length {n_frames}")

    if n_frames == 1:
        g_res = np.repeat(g, target_len, axis=0)
        h_res = np.repeat(h, target_len, axis=0)
        p_res = np.repeat(p, target_len, axis=0)
    else:
        t = np.linspace(0.0, float(n_frames - 1), target_len, dtype=np.float64)
        lo = np.floor(t).astype(np.int64)
        hi = np.minimum(lo + 1, n_frames - 1)
        alpha = (t - lo).astype(np.float32)
        w = alpha[:, None]
        g_res = (1.0 - w) * g[lo] + w * g[hi]

        p_lo = p[lo]
        p_hi = p[hi]
        p_res = ((1.0 - alpha) * p_lo.astype(np.float32) + alpha * p_hi.astype(np.float32)) >= 0.5
        both = p_lo & p_hi
        h_res = np.where(
            both[:, None],
            (1.0 - w) * h[lo] + w * h[hi],
            np.where(p_lo[:, None], h[lo], np.where(p_hi[:, None], h[hi], 0.0)),
        )

    g_norm = _l2_normalize(g_res)
    h_masked = np.where(p_res[:, None], h_res, 0.0)
    h_norm = _l2_normalize(h_masked)
    p_valid = p_res & (np.linalg.norm(h_norm, axis=-1) > 1e-6)
    return g_norm, h_norm, p_valid


def weighted_cosine_distance_matrix(
    q_global: np.ndarray,
    q_hand: np.ndarray,
    q_present: np.ndarray,
    e_global: np.ndarray,
    e_hand: np.ndarray,
    e_present: np.ndarray,
    global_weight: float = GLOBAL_WEIGHT,
    hand_weight: float = HAND_WEIGHT,
) -> np.ndarray:
    """Compute L x L weighted cosine distance matrix; degrades to pure global without hands."""
    sim_g = np.clip(q_global.astype(np.float32) @ e_global.astype(np.float32).T, -1.0, 1.0)
    dist_g = 1.0 - sim_g

    use_hand = (
        q_hand.shape[1] == e_hand.shape[1]
        and q_hand.shape[1] > 0
        and bool(np.any(q_present))
        and bool(np.any(e_present))
    )
    if not use_hand:
        return np.nan_to_num(dist_g, nan=1.0, posinf=2.0, neginf=0.0).astype(np.float32, copy=False)

    sim_h = np.clip(q_hand.astype(np.float32) @ e_hand.astype(np.float32).T, -1.0, 1.0)
    dist_h = 1.0 - sim_h
    hand_mask = np.outer(np.asarray(q_present, dtype=bool), np.asarray(e_present, dtype=bool))
    cost = np.where(hand_mask, global_weight * dist_g + hand_weight * dist_h, dist_g)
    return np.nan_to_num(cost, nan=1.0, posinf=2.0, neginf=0.0).astype(np.float32, copy=False)


def sakoe_chiba_dtw(cost: np.ndarray, band: int = DEFAULT_BAND) -> tuple[float, list[tuple[int, int]]]:
    """Pure NumPy Sakoe-Chiba banded DTW returning (mean_path_distance, warping_path)."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return 1.0, []
    eff_band = max(int(band), abs(n - m))
    inf = np.float64(1e18)
    dp = np.full((n, m), inf, dtype=np.float64)
    ptr = np.full((n, m), -1, dtype=np.int8)  # 0: diag, 1: up (i-1, j), 2: left (i, j-1)
    dp[0, 0] = float(cost[0, 0])

    for i in range(n):
        j_lo = max(0, i - eff_band)
        j_hi = min(m - 1, i + eff_band)
        for j in range(j_lo, j_hi + 1):
            if i == 0 and j == 0:
                continue
            best_val = inf
            best_dir = -1
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best_val:
                best_val = dp[i - 1, j - 1]
                best_dir = 0
            if i > 0 and dp[i - 1, j] < best_val:
                best_val = dp[i - 1, j]
                best_dir = 1
            if j > 0 and dp[i, j - 1] < best_val:
                best_val = dp[i, j - 1]
                best_dir = 2
            if best_dir >= 0:
                dp[i, j] = float(cost[i, j]) + best_val
                ptr[i, j] = best_dir

    path: list[tuple[int, int]] = []
    i, j = n - 1, m - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        direction = int(ptr[i, j])
        if direction == 0:
            i -= 1
            j -= 1
        elif direction == 1:
            i -= 1
        elif direction == 2:
            j -= 1
        else:
            break
    path.reverse()

    total_cost = float(dp[n - 1, m - 1])
    if not np.isfinite(total_cost) or not path:
        return 1.0, path
    return total_cost / float(len(path)), path


def _pair_dtw_scores(
    q_global: np.ndarray,
    q_hand: np.ndarray,
    q_present: np.ndarray,
    e_global: np.ndarray,
    e_hand: np.ndarray,
    e_present: np.ndarray,
    band: int = DEFAULT_BAND,
) -> tuple[float, list[float]]:
    cost = weighted_cosine_distance_matrix(
        q_global, q_hand, q_present, e_global, e_hand, e_present
    )
    mean_dist, path = sakoe_chiba_dtw(cost, band=band)
    dtw_sim = float(np.clip(1.0 - mean_dist, 0.0, 1.0))

    n = cost.shape[0]
    stage_bins: list[list[float]] = [[] for _ in range(NUM_SUBSTAGES)]
    for qi, ej in path:
        stage_idx = min(NUM_SUBSTAGES - 1, (qi * NUM_SUBSTAGES) // max(1, n))
        stage_bins[stage_idx].append(float(cost[qi, ej]))

    stage_sims: list[float] = []
    for values in stage_bins:
        dist = float(np.mean(values)) if values else mean_dist
        stage_sims.append(float(np.clip(1.0 - dist, 0.0, 1.0)))
    return dtw_sim, stage_sims


def _score_level(score: float) -> str:
    if score >= LEVEL_HIGH_THRESHOLD:
        return "high"
    if score >= LEVEL_MEDIUM_THRESHOLD:
        return "medium"
    return "low"


# ------------------------------------------------------------------ exemplar bank


def _load_manifest_datasets(
    manifest_path: Path,
    allowed_roles: set[str],
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets: list[dict[str, Any]] = []
    if "builtin" in allowed_roles:
        for item in manifest.get("builtInDatasets", []):
            directory = ROOT / item["directory"]
            datasets.append(
                {
                    "role": "builtin",
                    "video_id": item["id"],
                    "directory": directory,
                }
            )
    for item in manifest.get("extraDatasets", []):
        role = str(item.get("role", "")).strip().lower()
        if role not in allowed_roles:
            continue
        directory = ROOT / item["directory"]
        datasets.append(
            {
                "role": role,
                "video_id": directory.name,
                "directory": directory,
            }
        )
    return datasets


def _extract_labeled_segments(
    datasets: Sequence[Mapping[str, Any]],
    features_dir: Path,
    fps: float = FRAME_FPS,
    min_frames: int = MIN_EXEMPLAR_FRAMES,
) -> dict[str, list[dict[str, Any]]]:
    by_action: dict[str, list[dict[str, Any]]] = {a: [] for a in PENDULUM_ACTIONS}
    for entry in datasets:
        video_id = str(entry["video_id"])
        directory = Path(entry["directory"])
        npz_path = features_dir / f"{video_id}.npz"
        csv_path = directory / "action_segments.csv"
        if not npz_path.is_file() or not csv_path.is_file():
            continue
        with np.load(npz_path, allow_pickle=False) as z:
            g_all = z["global"]
            h_all = z["hand"]
            p_all = z["present"]
        n_total = len(g_all)
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                step_label = (row.get("step_label") or "").strip()
                action = PENDULUM_STEP_TO_ACTION.get(step_label)
                if action is None:
                    continue
                try:
                    start_s = float(row["start_s"])
                    end_s = float(row["end_s"])
                except (KeyError, ValueError):
                    continue
                if end_s <= start_s:
                    continue
                start_idx = max(0, min(n_total, int(round(start_s * fps))))
                end_idx = max(start_idx, min(n_total, int(round(end_s * fps))))
                n_seg = end_idx - start_idx
                if n_seg < min_frames:
                    continue
                g_res, h_res, p_res = resample_step_features(
                    g_all[start_idx:end_idx],
                    h_all[start_idx:end_idx],
                    p_all[start_idx:end_idx],
                    target_len=RESAMPLE_LENGTH,
                )
                seg_id = (row.get("segment_id") or f"{start_idx}_{end_idx}").strip()
                by_action[action].append(
                    {
                        "exemplar_id": f"{video_id}#seg{seg_id}",
                        "video_id": video_id,
                        "role": str(entry["role"]),
                        "action": action,
                        "start_s": start_s,
                        "end_s": end_s,
                        "frame_count": n_seg,
                        "global": g_res,
                        "hand": h_res,
                        "present": p_res,
                    }
                )
    return by_action


def _select_representative_exemplars(
    candidates: list[dict[str, Any]],
    max_per_action: int = DEFAULT_MAX_EXEMPLARS_PER_ACTION,
    band: int = DEFAULT_BAND,
) -> list[dict[str, Any]]:
    """Select diverse, central (high-consensus) exemplars from training candidates."""
    if len(candidates) <= max_per_action:
        return list(candidates)

    n = len(candidates)
    sim_matrix = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            score, _ = _pair_dtw_scores(
                candidates[i]["global"],
                candidates[i]["hand"],
                candidates[i]["present"],
                candidates[j]["global"],
                candidates[j]["hand"],
                candidates[j]["present"],
                band=band,
            )
            sim_matrix[i, j] = score
            sim_matrix[j, i] = score

    # Mean similarity to all other candidates (prefer different videos when possible)
    centrality = np.zeros(n, dtype=np.float64)
    for i in range(n):
        other_vid = [j for j in range(n) if candidates[j]["video_id"] != candidates[i]["video_id"]]
        pool = other_vid if other_vid else [j for j in range(n) if j != i]
        centrality[i] = float(np.mean(sim_matrix[i, pool])) if pool else 1.0

    order = sorted(range(n), key=lambda idx: (-centrality[idx], -candidates[idx]["frame_count"]))
    selected: list[dict[str, Any]] = []
    used_videos: set[str] = set()
    for idx in order:
        if len(selected) >= max_per_action:
            break
        vid = candidates[idx]["video_id"]
        if vid in used_videos:
            continue
        selected.append(candidates[idx])
        used_videos.add(vid)
    if len(selected) < max_per_action:
        chosen_ids = {item["exemplar_id"] for item in selected}
        for idx in order:
            if len(selected) >= max_per_action:
                break
            if candidates[idx]["exemplar_id"] not in chosen_ids:
                selected.append(candidates[idx])
    return selected


def build_exemplar_bank(
    manifest_path: Path = DEFAULT_MANIFEST,
    features_dir: Path = DEFAULT_FEATURES_DIR,
    output_path: Path = DEFAULT_EXEMPLAR_BANK,
    max_per_action: int = DEFAULT_MAX_EXEMPLARS_PER_ACTION,
    band: int = DEFAULT_BAND,
) -> dict[str, Any]:
    """Build compact L=24 L2-normalized exemplar bank strictly from builtin/train videos."""
    train_datasets = _load_manifest_datasets(manifest_path, allowed_roles={"builtin", "train"})
    candidates_by_action = _extract_labeled_segments(train_datasets, features_dir)

    globals_list: list[np.ndarray] = []
    hands_list: list[np.ndarray] = []
    presents_list: list[np.ndarray] = []
    actions_list: list[str] = []
    ids_list: list[str] = []
    videos_list: list[str] = []
    counts: dict[str, int] = {}

    for action in PENDULUM_ACTIONS:
        chosen = _select_representative_exemplars(
            candidates_by_action[action],
            max_per_action=max_per_action,
            band=band,
        )
        counts[action] = len(chosen)
        for item in chosen:
            globals_list.append(item["global"].astype(np.float16))
            hands_list.append(item["hand"].astype(np.float16))
            presents_list.append(item["present"].astype(bool))
            actions_list.append(action)
            ids_list.append(item["exemplar_id"])
            videos_list.append(item["video_id"])

    if not globals_list:
        raise RuntimeError("No training pendulum exemplars could be extracted")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": "step-exemplars-v1",
        "manifest": str(manifest_path),
        "resampleLength": RESAMPLE_LENGTH,
        "numSubstages": NUM_SUBSTAGES,
        "band": band,
        "globalWeight": GLOBAL_WEIGHT,
        "handWeight": HAND_WEIGHT,
        "countsByAction": counts,
        "allowedRoles": ["builtin", "train"],
    }
    np.savez_compressed(
        output_path,
        global_features=np.stack(globals_list, axis=0),
        hand_features=np.stack(hands_list, axis=0),
        hand_present=np.stack(presents_list, axis=0),
        actions=np.asarray(actions_list, dtype="<U32"),
        exemplar_ids=np.asarray(ids_list, dtype="<U96"),
        video_ids=np.asarray(videos_list, dtype="<U64"),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return load_exemplar_bank(output_path)


def load_exemplar_bank(bank_path: Path | str = DEFAULT_EXEMPLAR_BANK) -> dict[str, Any]:
    """Load an exemplar bank .npz into an in-memory dictionary keyed by action."""
    path = Path(bank_path)
    with np.load(path, allow_pickle=False) as z:
        g_all = z["global_features"].astype(np.float32)
        h_all = z["hand_features"].astype(np.float32)
        p_all = z["hand_present"].astype(bool)
        actions = [str(a) for a in z["actions"].tolist()]
        exemplar_ids = [str(e) for e in z["exemplar_ids"].tolist()]
        video_ids = [str(v) for v in z["video_ids"].tolist()]
        meta_raw = str(z["metadata_json"].item()) if "metadata_json" in z.files else "{}"
        metadata = json.loads(meta_raw)

    by_action: dict[str, list[dict[str, Any]]] = {a: [] for a in PENDULUM_ACTIONS}
    for idx, action in enumerate(actions):
        by_action.setdefault(action, []).append(
            {
                "exemplar_id": exemplar_ids[idx],
                "video_id": video_ids[idx],
                "action": action,
                "global": _l2_normalize(g_all[idx]),
                "hand": _l2_normalize(np.where(p_all[idx][:, None], h_all[idx], 0.0)),
                "present": p_all[idx],
            }
        )
    return {
        "version": metadata.get("version", "step-exemplars-v1"),
        "path": str(path),
        "metadata": metadata,
        "by_action": by_action,
    }


# ------------------------------------------------------------------ alignment API


def align_step_sequence(
    action: str,
    global_features: np.ndarray,
    hand_features: np.ndarray | None,
    hand_present: np.ndarray | None,
    bank: Mapping[str, Any],
    *,
    band: int = DEFAULT_BAND,
    top_k: int = TOP_K_EXEMPLARS,
    exclude_video_id: str | None = None,
) -> dict[str, Any]:
    """Align one step feature sequence against exemplars of `action`."""
    if action not in STEP_SUBSTAGE_NAMES:
        raise ValueError(f"Unsupported pendulum action for step alignment: {action!r}")

    stage_names = STEP_SUBSTAGE_NAMES[action]
    g_raw = _sanitize_2d(global_features)
    n_frames = g_raw.shape[0]
    if hand_present is not None and len(hand_present) == n_frames and n_frames > 0:
        hand_ratio = float(np.mean(np.asarray(hand_present, dtype=bool)))
    else:
        hand_ratio = 0.0

    if n_frames < MIN_SEGMENT_FRAMES:
        return {
            "dtwScore": 0.0,
            "stageScores": [0.0, 0.0, 0.0],
            "stageNames": list(stage_names),
            "weakestStage": stage_names[0],
            "matchedExemplar": None,
            "level": "low",
            "frameCount": int(n_frames),
            "handRatio": round(hand_ratio, 4),
            "shortSegment": True,
        }

    exemplars = [
        ex
        for ex in bank.get("by_action", {}).get(action, [])
        if exclude_video_id is None or ex.get("video_id") != exclude_video_id
    ]
    if not exemplars:
        return {
            "dtwScore": 0.0,
            "stageScores": [0.0, 0.0, 0.0],
            "stageNames": list(stage_names),
            "weakestStage": stage_names[0],
            "matchedExemplar": None,
            "level": "low",
            "frameCount": int(n_frames),
            "handRatio": round(hand_ratio, 4),
            "shortSegment": False,
        }

    q_g, q_h, q_p = resample_step_features(
        g_raw, hand_features, hand_present, target_len=RESAMPLE_LENGTH
    )

    scored: list[tuple[float, list[float], str]] = []
    for ex in exemplars:
        dtw_sim, stage_sims = _pair_dtw_scores(
            q_g, q_h, q_p, ex["global"], ex["hand"], ex["present"], band=band
        )
        scored.append((dtw_sim, stage_sims, str(ex["exemplar_id"])))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = scored[: max(1, min(top_k, len(scored)))]

    dtw_score = float(np.mean([item[0] for item in chosen]))
    stage_scores = [
        float(np.mean([item[1][s] for item in chosen])) for s in range(NUM_SUBSTAGES)
    ]
    weakest_idx = int(np.argmin(stage_scores))
    return {
        "dtwScore": round(dtw_score, 4),
        "stageScores": [round(s, 4) for s in stage_scores],
        "stageNames": list(stage_names),
        "weakestStage": stage_names[weakest_idx],
        "matchedExemplar": chosen[0][2],
        "level": _score_level(dtw_score),
        "frameCount": int(n_frames),
        "handRatio": round(hand_ratio, 4),
        "shortSegment": False,
    }


def _format_hint(result: Mapping[str, Any]) -> str:
    if result.get("shortSegment"):
        return f"动作时序对齐参考：有效片段较短（{result.get('frameCount', 0)}帧），建议人工复核操作完整度"
    score = float(result["dtwScore"])
    weakest = str(result["weakestStage"])
    level = str(result["level"])
    if level == "high":
        return f"动作时序对齐参考：{score:.2f}（较高），微阶段相对最弱环节为「{weakest}」"
    if level == "medium":
        return f"动作时序对齐参考：{score:.2f}（中等），建议复核「{weakest}」微阶段动作规范性"
    return f"动作时序对齐参考：{score:.2f}（偏低），建议重点复核「{weakest}」微阶段操作是否完整规范"


def evaluate_pendulum_alignment(
    dino: Mapping[str, np.ndarray],
    observations: Sequence[Mapping[str, Any]],
    bank: Mapping[str, Any] | Path | str | None = None,
    *,
    fps: float = FRAME_FPS,
    band: int = DEFAULT_BAND,
) -> dict[str, Any]:
    """Evaluate per-step temporal alignment for a pendulum video, keyed by mechanics step.id."""
    t0 = time.perf_counter()
    loaded_bank: Mapping[str, Any]
    if bank is None:
        loaded_bank = load_exemplar_bank(DEFAULT_EXEMPLAR_BANK)
    elif isinstance(bank, (Path, str)):
        loaded_bank = load_exemplar_bank(bank)
    else:
        loaded_bank = bank

    g_all = _sanitize_2d(dino["global"])
    n_total = g_all.shape[0]
    h_all = _sanitize_2d(dino["hand"]) if "hand" in dino and dino["hand"] is not None else None
    p_all = np.asarray(dino["present"], dtype=bool).reshape(-1) if "present" in dino and dino["present"] is not None else None

    obs_by_action: dict[str, list[Mapping[str, Any]]] = {}
    for obs in observations:
        label = str(obs.get("label", ""))
        if label in ACTION_TO_MECHANICS_STEP_ID:
            obs_by_action.setdefault(label, []).append(obs)

    steps_out: dict[str, dict[str, Any]] = {}
    for action in PENDULUM_ACTIONS:
        segs = obs_by_action.get(action)
        if not segs:
            continue
        step_id = ACTION_TO_MECHANICS_STEP_ID[action]

        best_result: dict[str, Any] | None = None
        slices: list[tuple[int, int]] = []
        for seg in sorted(segs, key=lambda item: float(item.get("start", 0.0))):
            start_s = float(seg.get("start", 0.0))
            end_s = float(seg.get("end", start_s))
            start_idx = max(0, min(n_total, int(round(start_s * fps))))
            end_idx = max(start_idx, min(n_total, int(round(end_s * fps))))
            slices.append((start_idx, end_idx))
            if end_idx - start_idx >= MIN_SEGMENT_FRAMES:
                res = align_step_sequence(
                    action,
                    g_all[start_idx:end_idx],
                    h_all[start_idx:end_idx] if h_all is not None else None,
                    p_all[start_idx:end_idx] if p_all is not None else None,
                    loaded_bank,
                    band=band,
                )
                if best_result is None or (res["dtwScore"], res["frameCount"]) > (
                    best_result["dtwScore"],
                    best_result["frameCount"],
                ):
                    best_result = res

        if best_result is None:
            # All individual segments were < MIN_SEGMENT_FRAMES; concatenate or return safe short fallback
            indices = [idx for s, e in slices for idx in range(s, e)]
            if indices:
                g_sub = g_all[indices]
                h_sub = h_all[indices] if h_all is not None else None
                p_sub = p_all[indices] if p_all is not None else None
            else:
                g_sub = np.zeros((0, g_all.shape[1]), dtype=np.float32)
                h_sub = np.zeros((0, h_all.shape[1]), dtype=np.float32) if h_all is not None else None
                p_sub = np.zeros((0,), dtype=bool) if p_all is not None else None
            best_result = align_step_sequence(action, g_sub, h_sub, p_sub, loaded_bank, band=band)

        steps_out[step_id] = {
            "stepId": step_id,
            "action": action,
            **best_result,
            "hint": _format_hint(best_result),
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "version": str(loaded_bank.get("version", "step-exemplars-v1")),
        "fps": fps,
        "elapsedMs": round(elapsed_ms, 2),
        "steps": steps_out,
    }


# ------------------------------------------------------------------ calibration & CLI


def _roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure NumPy (no sklearn dependency)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Pairwise comparison: pos[:, None] vs neg[None, :]
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def evaluate_discriminability(
    segments_by_action: Mapping[str, list[dict[str, Any]]],
    bank: Mapping[str, Any],
    *,
    leave_one_video_out: bool = False,
    band: int = DEFAULT_BAND,
) -> dict[str, Any]:
    """Compute same-step vs cross-step median gap and ROC-AUC."""
    same_scores: list[float] = []
    cross_scores: list[float] = []
    per_action: dict[str, dict[str, float]] = {}

    for true_action in PENDULUM_ACTIONS:
        a_same: list[float] = []
        a_cross: list[float] = []
        for seg in segments_by_action.get(true_action, []):
            exclude_vid = seg["video_id"] if leave_one_video_out else None
            for cand_action in PENDULUM_ACTIONS:
                res = align_step_sequence(
                    cand_action,
                    seg["global"],
                    seg["hand"],
                    seg["present"],
                    bank,
                    band=band,
                    exclude_video_id=exclude_vid,
                )
                if res["matchedExemplar"] is None:
                    continue
                if cand_action == true_action:
                    a_same.append(res["dtwScore"])
                    same_scores.append(res["dtwScore"])
                else:
                    a_cross.append(res["dtwScore"])
                    cross_scores.append(res["dtwScore"])
        if a_same and a_cross:
            per_action[true_action] = {
                "sameMedian": round(float(np.median(a_same)), 4),
                "crossMedian": round(float(np.median(a_cross)), 4),
                "medianGap": round(float(np.median(a_same) - np.median(a_cross)), 4),
                "rocAuc": round(_roc_auc(a_same, a_cross), 4),
                "nSame": len(a_same),
                "nCross": len(a_cross),
            }

    overall_same_med = float(np.median(same_scores)) if same_scores else float("nan")
    overall_cross_med = float(np.median(cross_scores)) if cross_scores else float("nan")
    return {
        "sameMedian": round(overall_same_med, 4),
        "crossMedian": round(overall_cross_med, 4),
        "medianGap": round(overall_same_med - overall_cross_med, 4),
        "rocAuc": round(_roc_auc(same_scores, cross_scores), 4),
        "nSame": len(same_scores),
        "nCross": len(cross_scores),
        "perAction": per_action,
    }


def _benchmark_video_cpu_ms(
    val_datasets: Sequence[Mapping[str, Any]],
    features_dir: Path,
    bank: Mapping[str, Any],
) -> float:
    """Measure average extra CPU latency (ms) per full pendulum video."""
    timings: list[float] = []
    for entry in val_datasets:
        vid = str(entry["video_id"])
        npz_path = features_dir / f"{vid}.npz"
        csv_path = Path(entry["directory"]) / "action_segments.csv"
        if not npz_path.is_file() or not csv_path.is_file():
            continue
        with np.load(npz_path, allow_pickle=False) as z:
            dino = {"global": z["global"], "hand": z["hand"], "present": z["present"]}
        obs: list[dict[str, Any]] = []
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                action = PENDULUM_STEP_TO_ACTION.get((row.get("step_label") or "").strip())
                if action is None:
                    continue
                obs.append({"label": action, "start": float(row["start_s"]), "end": float(row["end_s"])})
        out = evaluate_pendulum_alignment(dino, obs, bank)
        timings.append(float(out["elapsedMs"]))
    return round(float(np.mean(timings)), 2) if timings else 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build & calibrate pendulum step alignment exemplar bank.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_EXEMPLAR_BANK)
    parser.add_argument("--max-per-action", type=int, default=DEFAULT_MAX_EXEMPLARS_PER_ACTION)
    parser.add_argument("--band", type=int, default=DEFAULT_BAND)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    bank = build_exemplar_bank(
        manifest_path=args.manifest,
        features_dir=args.features_dir,
        output_path=args.output,
        max_per_action=args.max_per_action,
        band=args.band,
    )
    size_bytes = args.output.stat().st_size

    train_datasets = _load_manifest_datasets(args.manifest, allowed_roles={"builtin", "train"})
    val_datasets = _load_manifest_datasets(args.manifest, allowed_roles={"validation"})
    train_segs = _extract_labeled_segments(train_datasets, args.features_dir)
    val_segs = _extract_labeled_segments(val_datasets, args.features_dir)

    loo_metrics = evaluate_discriminability(
        train_segs, bank, leave_one_video_out=True, band=args.band
    )
    val_metrics = evaluate_discriminability(
        val_segs, bank, leave_one_video_out=False, band=args.band
    )
    val_cpu_ms = _benchmark_video_cpu_ms(val_datasets, args.features_dir, bank)

    report = {
        "bankPath": str(args.output),
        "bankSizeBytes": size_bytes,
        "bankSizeMB": round(size_bytes / (1024 * 1024), 3),
        "countsByAction": bank["metadata"]["countsByAction"],
        "loo": loo_metrics,
        "validation": val_metrics,
        "avgVideoCpuMs": val_cpu_ms,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
