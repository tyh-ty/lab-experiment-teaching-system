"""Pure helper utilities for backend path resolution, cross-model NMS, and evidence-based legacy scoring."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Sequence


def _resolve_optional_dir_env(env: Mapping[str, str], name: str) -> Path | None:
    raw = (env.get(name) or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Configured {name} does not exist: {path}")
    return path


def resolve_backend_paths(
    base_dir: Path,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve (model_dir, project_dir, weights_dir) from env vars or module-relative defaults.

    Never hardcodes machine-specific absolute paths; fails loudly if an explicit env path is invalid.
    """
    env_map = os.environ if env is None else env
    base = Path(base_dir).resolve()

    model_dir = _resolve_optional_dir_env(env_map, "LAB_MODEL_DIR")
    if model_dir is None:
        model_dir = base / "models" / "skeleton_models"

    project_dir = _resolve_optional_dir_env(env_map, "LAB_PROJECT_DIR")
    if project_dir is None:
        project_dir = base

    weights_dir = _resolve_optional_dir_env(env_map, "LAB_WEIGHTS_DIR")
    if weights_dir is None:
        weights_dir = project_dir if (project_dir / "lab_detector_v5.pt").exists() else base / "models"

    return model_dir, project_dir, weights_dir


def _box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    xx1 = max(float(box_a[0]), float(box_b[0]))
    yy1 = max(float(box_a[1]), float(box_b[1]))
    xx2 = min(float(box_a[2]), float(box_b[2]))
    yy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def deduplicate_detections_nms(
    detections: Sequence[dict],
    iou_thresh: float = 0.45,
) -> list[dict]:
    """Apply per-class IoU NMS across detections from one or multiple YOLO models."""
    by_class: dict[str, list[dict]] = {}
    for det in detections:
        cls_name = str(det.get("class") or "").strip()
        if not cls_name:
            continue
        by_class.setdefault(cls_name, []).append(det)

    kept: list[dict] = []
    for cls_dets in by_class.values():
        ordered = sorted(cls_dets, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        cls_kept: list[dict] = []
        for candidate in ordered:
            cand_box = candidate.get("bbox")
            if cand_box is None or len(cand_box) != 4:
                cls_kept.append(candidate)
                continue
            if all(
                prev.get("bbox") is None
                or len(prev["bbox"]) != 4
                or _box_iou(cand_box, prev["bbox"]) < iou_thresh
                for prev in cls_kept
            ):
                cls_kept.append(candidate)
        kept.extend(cls_kept)

    kept.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    return kept


def score_semantic_step(
    *,
    seen: bool,
    duration: float,
    order_ok: bool,
    cycle_count: int,
    experiment: str,
    state: str,
    seen_objects: Sequence[str] | None = None,
    expected_objects: Sequence[str] | None = None,
) -> dict:
    """Evidence-accumulated heuristic step score without an automatic 60-point floor."""
    if not seen:
        return {
            "score": 0,
            "status": "missing",
            "comment": "未检测到此步骤",
            "issue": "未检测到此步骤",
            "scoreDetail": "未观察到对应动作证据，计 0 分（待复核）",
        }

    score = 0
    parts: list[str] = []
    comments: list[str] = []
    issues: list[str] = []

    # 1. Observed state evidence (+30)
    score += 30
    parts.append("状态证据 +30")

    # 2. Duration evidence (+25 reasonable / +10 too long)
    if duration <= 30:
        score += 25
        comments.append(f"时长合理 ({duration:.1f}s)")
        parts.append("时长证据 +25")
    else:
        score += 10
        dur_note = f"时长偏长 ({duration:.1f}s)"
        comments.append(dur_note)
        issues.append(dur_note)
        parts.append("时长证据 +10")

    # 3. Sequence order evidence (+25)
    if order_ok:
        score += 25
        comments.append("顺序正确")
        parts.append("顺序证据 +25")
    else:
        issues.append("步骤顺序异常")
        parts.append("顺序证据 +0")

    # 4. Equipment or repetition evidence (+20)
    if experiment == "spring" and expected_objects:
        observed = set(seen_objects or ())
        hit = next((obj for obj in expected_objects if obj in observed), None)
        if hit:
            score += 20
            comments.append(f"检测到预期器材({hit})")
            parts.append("器材证据 +20")
        else:
            comments.append("未检测到预期器材")
            issues.append("未检测到预期器材")
            parts.append("器材证据 +0")
    else:
        if cycle_count >= 2:
            score += 20
            comments.append(f"完成{cycle_count}轮采集")
            parts.append("循环证据 +20")
        elif cycle_count == 1:
            score += 10
            comments.append("完成1轮采集")
            parts.append("循环证据 +10")
        else:
            parts.append("循环证据 +0")

    score = max(0, min(100, score))
    status = "correct" if score >= 85 else ("warning" if score >= 60 else "error")
    return {
        "score": score,
        "status": status,
        "comment": "，".join(comments),
        "issue": "；".join(issues) if issues else None,
        "scoreDetail": "；".join(parts),
    }


def score_generic_step(
    *,
    matched: bool,
    match_degraded: bool,
    dur_bonus: int,
    dur_comment: str,
    obj_bonus: int,
    obj_comment: str,
    hand_penalty: int,
) -> dict:
    """Evidence-accumulated custom-step score without an automatic 60-point floor."""
    if not matched:
        return {
            "score": 0,
            "status": "missing",
            "comment": "",
            "issue": "未检测到此步骤",
            "scoreDetail": "未观察到匹配动作片段，计 0 分（待复核）",
        }

    score = 0
    detail_parts: list[str] = []
    issues: list[str] = []
    comment = dur_comment

    # 1. Signal match evidence (full: +40, degraded: +20 adjusted by hand strictness)
    if match_degraded:
        match_pts = max(0, 20 + hand_penalty)
        score += match_pts
        detail_parts.append(f"降级匹配证据 +{match_pts}（未检测到手部）")
        if hand_penalty < 0:
            comment += "（未检测到手部）"
            issues.append("未检测到手部")
    else:
        score += 40
        detail_parts.append("信号完全匹配证据 +40")

    # 2. Duration evidence (map legacy dur_bonus [5..20] into [10..35])
    dur_pts = 35 if dur_bonus >= 20 else (20 if dur_bonus >= 10 else 10)
    score += dur_pts
    detail_parts.append(f"时长证据 +{dur_pts}（{dur_comment}）")
    if "时长偏" in dur_comment:
        issues.append(dur_comment)

    # 3. Equipment evidence (+25 matched / +15 neutral / +0 missing expected)
    if obj_bonus > 0:
        obj_pts = 25
    elif obj_bonus < 0:
        obj_pts = 0
        issues.append("未检测到预期器材")
    else:
        obj_pts = 15
    score += obj_pts
    comment += obj_comment
    detail_parts.append(f"器材证据 +{obj_pts}{obj_comment}")

    score = max(0, min(100, score))
    status = "correct" if score >= 85 else ("warning" if score >= 60 else "error")
    return {
        "score": score,
        "status": status,
        "comment": comment,
        "issue": "；".join(issues) if issues else None,
        "scoreDetail": "；".join(detail_parts),
    }
