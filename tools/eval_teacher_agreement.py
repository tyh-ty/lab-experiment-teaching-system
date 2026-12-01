"""Evaluate agreement between automatic model scoring and teacher reviews (Cohen's kappa & MAE).

Reads paired raw auto-evaluations (`analysis_tasks.result_path`) and teacher-reviewed evaluations
(`analysis_task_reviews.evaluation`) directly from SQLite (or from a JSON pairs file), computes
step-level Cohen's kappa (3-tier: zero/partial/full & binary pass/fail), overall score MAE, bias,
error buckets, and writes both JSON and Markdown dashboards.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "backend/output/analysis-tasks.sqlite3"


def _step_tier(score: float | None, max_score: float) -> str | None:
    if score is None or max_score <= 0:
        return None
    if score <= 0:
        return "zero"
    if score >= max_score - 1e-6:
        return "full"
    return "partial"


def cohens_kappa(y_auto: list[str], y_teacher: list[str], labels: tuple[str, ...]) -> float | None:
    """Compute unweighted Cohen's kappa over categorical labels; returns None when undefined."""
    n = len(y_auto)
    if n == 0 or len(y_teacher) != n:
        return None
    po = sum(a == b for a, b in zip(y_auto, y_teacher)) / n
    pe = 0.0
    for lbl in labels:
        pa = sum(a == lbl for a in y_auto) / n
        pb = sum(b == lbl for b in y_teacher) / n
        pe += pa * pb
    if abs(1.0 - pe) < 1e-12:
        # Degenerate single-class distribution (denominator = 0): kappa is statistically undefined.
        return None
    return (po - pe) / (1.0 - pe)


def load_pairs_from_sqlite(db_path: Path) -> list[dict[str, Any]]:
    """Load (auto_eval, teacher_eval) pairs from analysis_tasks + analysis_task_reviews."""
    if not db_path.is_file():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    pairs: list[dict[str, Any]] = []
    try:
        rows = conn.execute(
            """
            SELECT t.task_id, t.video_path, t.result_path, r.revision, r.evaluation, r.updated_at
            FROM analysis_task_reviews r
            JOIN analysis_tasks t ON t.task_id = r.task_id
            WHERE t.result_path IS NOT NULL
            ORDER BY r.updated_at ASC
            """
        ).fetchall()
        result_dir = db_path.parent / "task-results"
        for row in rows:
            raw_rp = Path(row["result_path"])
            res_path = raw_rp if raw_rp.is_absolute() else (result_dir / raw_rp)
            if not res_path.is_file():
                continue
            try:
                raw_payload = json.loads(res_path.read_text(encoding="utf-8"))
                auto_eval = raw_payload.get("experimentEvaluation")
                teacher_eval = json.loads(row["evaluation"])
            except (OSError, json.JSONDecodeError, TypeError):
                continue
            if not isinstance(auto_eval, dict) or not isinstance(teacher_eval, dict):
                continue
            pairs.append(
                {
                    "taskId": row["task_id"],
                    "videoPath": row["video_path"],
                    "revision": row["revision"],
                    "updatedAt": row["updated_at"],
                    "auto": auto_eval,
                    "teacher": teacher_eval,
                }
            )
    finally:
        conn.close()
    return pairs


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _extract_valid_step_pairs(item: dict[str, Any]) -> tuple[list[tuple[float, float, float]], int]:
    """Extract matched, finite, non-teacher_confirm (auto_score, teacher_score, max_score) tuples."""
    auto = item.get("auto")
    teacher = item.get("teacher")
    if not isinstance(auto, dict) or not isinstance(teacher, dict):
        return [], 0
    a_steps = {s["id"]: s for s in auto.get("steps", []) if isinstance(s, dict) and s.get("id")}
    matched: list[tuple[float, float, float]] = []
    teacher_confirm_steps = 0
    seen_ids: set[str] = set()
    for ts in teacher.get("steps", []):
        if not isinstance(ts, dict):
            continue
        sid = ts.get("id")
        if not isinstance(sid, str) or sid in seen_ids:
            continue
        a_step = a_steps.get(sid)
        if not a_step:
            continue
        seen_ids.add(sid)
        if a_step.get("status") == "teacher_confirm":
            teacher_confirm_steps += 1
            continue
        a_sc = a_step.get("score")
        t_sc = ts.get("score")
        mx = ts.get("maxScore") or a_step.get("maxScore") or 0.0
        if not (_is_finite_number(a_sc) and _is_finite_number(t_sc) and _is_finite_number(mx) and float(mx) > 0):
            continue
        matched.append((float(a_sc), float(t_sc), float(mx)))
    return matched, teacher_confirm_steps


def filter_and_deduplicate_valid_pairs(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only pairs with a real independent videoPath, finite overall scores, and >=1 paired step,
    then deduplicate by (protocolId, normalized videoPath) so each video contributes at most once."""
    ordered_keys: list[tuple[str, str]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for item in pairs:
        if not isinstance(item, dict):
            continue
        auto = item.get("auto")
        teacher = item.get("teacher")
        if not isinstance(auto, dict) or not isinstance(teacher, dict):
            continue
        vpath = item.get("videoPath")
        if not isinstance(vpath, str) or not vpath.strip():
            continue
        if not (_is_finite_number(auto.get("overallScore")) and _is_finite_number(teacher.get("overallScore"))):
            continue
        matched_steps, _ = _extract_valid_step_pairs(item)
        if not matched_steps:
            continue
        exp_id = str(auto.get("protocolId") or teacher.get("protocolId") or "unknown")
        key = (exp_id, vpath.strip().lower())
        if key not in by_key:
            ordered_keys.append(key)
        by_key[key] = item
    return [by_key[k] for k in ordered_keys]


def evaluate_pairs(
    pairs: list[dict[str, Any]],
    *,
    min_tasks_for_gate: int = 10,
    kappa_gate: float = 0.70,
    mae_gate: float = 8.0,
) -> dict[str, Any]:
    # Evaluate kappa, MAE, and counts strictly over the SAME deduplicated valid-video cohort.
    valid_cohort = filter_and_deduplicate_valid_pairs(pairs)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid_cohort:
        exp_id = str(item["auto"].get("protocolId") or item["teacher"].get("protocolId") or "unknown")
        grouped[exp_id].append(item)

    # Ensure protocols present in raw pairs (even if all invalid) still appear as INSUFFICIENT_DATA.
    for item in pairs:
        if isinstance(item, dict) and isinstance(item.get("auto"), dict):
            exp_id = str(item["auto"].get("protocolId") or (item.get("teacher") or {}).get("protocolId") or "unknown")
            grouped.setdefault(exp_id, [])

    def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        overall_abs_err: list[float] = []
        overall_signed_err: list[float] = []
        tier_auto: list[str] = []
        tier_teacher: list[str] = []
        bin_auto: list[str] = []
        bin_teacher: list[str] = []
        step_abs_err: list[float] = []
        exact_matches = 0
        teacher_confirm_steps = 0
        false_credit = 0
        false_zero = 0
        partial_drift = 0

        for it in items:
            a_ov = float(it["auto"]["overallScore"])
            t_ov = float(it["teacher"]["overallScore"])
            diff = a_ov - t_ov
            overall_abs_err.append(abs(diff))
            overall_signed_err.append(diff)

            matched_steps, tc_count = _extract_valid_step_pairs(it)
            teacher_confirm_steps += tc_count
            for a_sc_f, t_sc_f, mx_f in matched_steps:
                step_abs_err.append(abs(a_sc_f - t_sc_f))
                if abs(a_sc_f - t_sc_f) < 1e-6:
                    exact_matches += 1
                ta = _step_tier(a_sc_f, mx_f)
                tt = _step_tier(t_sc_f, mx_f)
                if ta and tt:
                    tier_auto.append(ta)
                    tier_teacher.append(tt)
                    bin_auto.append("pass" if a_sc_f > 0 else "fail")
                    bin_teacher.append("pass" if t_sc_f > 0 else "fail")
                    if a_sc_f > 0 and t_sc_f <= 0:
                        false_credit += 1
                    elif a_sc_f <= 0 and t_sc_f > 0:
                        false_zero += 1
                    elif abs(a_sc_f - t_sc_f) >= 1e-6:
                        partial_drift += 1

        n_valid_videos = len(items)
        n_steps = len(tier_auto)
        k_tier = cohens_kappa(tier_auto, tier_teacher, ("zero", "partial", "full"))
        k_bin = cohens_kappa(bin_auto, bin_teacher, ("fail", "pass"))
        mae_overall = (sum(overall_abs_err) / len(overall_abs_err)) if overall_abs_err else None
        bias_overall = (sum(overall_signed_err) / len(overall_signed_err)) if overall_signed_err else None
        mae_step = (sum(step_abs_err) / len(step_abs_err)) if step_abs_err else None
        exact_rate = (exact_matches / n_steps) if n_steps else None

        sufficient = (
            n_valid_videos >= min_tasks_for_gate
            and n_steps >= min_tasks_for_gate
            and _is_finite_number(k_tier)
            and _is_finite_number(mae_overall)
        )
        if not sufficient:
            gate_status = "INSUFFICIENT_DATA"
        elif float(k_tier) >= kappa_gate and float(mae_overall) <= mae_gate:
            gate_status = "READY_AUTO"
        else:
            gate_status = "ASSISTED_MANUAL"

        return {
            "n_tasks": n_valid_videos,
            "n_unique_videos": n_valid_videos,
            "n_valid_paired_tasks": n_valid_videos,
            "n_scored_pairs": len(overall_abs_err),
            "n_steps_paired": n_steps,
            "teacher_confirm_steps": teacher_confirm_steps,
            "overall_score_mae": round(mae_overall, 3) if mae_overall is not None else None,
            "overall_score_bias": round(bias_overall, 3) if bias_overall is not None else None,
            "step_score_mae": round(mae_step, 3) if mae_step is not None else None,
            "step_exact_agreement": round(exact_rate, 4) if exact_rate is not None else None,
            "step_kappa_3tier": round(k_tier, 4) if k_tier is not None else None,
            "step_kappa_binary": round(k_bin, 4) if k_bin is not None else None,
            "error_buckets": {
                "false_credit": false_credit,
                "false_zero": false_zero,
                "partial_drift": partial_drift,
            },
            "gate_status": gate_status,
        }

    by_exp = {exp_id: _summarize(items) for exp_id, items in sorted(grouped.items())}
    return {
        "gate_thresholds": {
            "min_tasks": min_tasks_for_gate,
            "min_kappa_3tier": kappa_gate,
            "max_overall_mae": mae_gate,
        },
        "overall": _summarize(valid_cohort),
        "by_experiment": by_exp,
    }


def render_markdown(report: dict[str, Any]) -> str:
    th = report["gate_thresholds"]
    ov = report["overall"]
    lines = [
        "# 教师终评一致率仪表盘（自动评分 vs 教师复核）",
        "",
        f"- 准入门槛：`n_tasks >= {th['min_tasks']}`、`3档 Cohen's κ >= {th['min_kappa_3tier']:.2f}`、`总分 MAE <= {th['max_overall_mae']:.1f}`",
        f"- 当前样本总计：`{ov['n_tasks']}` 条已复核任务，`{ov['n_steps_paired']}` 个自动评分对照步骤，`{ov['teacher_confirm_steps']}` 个书签待确认步骤",
        "",
        "| 实验 ID | 复核条数 | 对照步数 | 步骤 κ (3档) | 步骤 κ (二值) | 总分 MAE | 平均偏差 | 误给分/误零分 | 准入状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    def _fmt(v: float | None, pct: bool = False) -> str:
        if v is None:
            return "—"
        return f"{v:.1%}" if pct else f"{v:.2f}"

    if not report["by_experiment"]:
        lines.append("| *(尚无已复核任务)* | 0 | 0 | — | — | — | — | 0/0 | INSUFFICIENT_DATA |")
    else:
        for exp_id, row in report["by_experiment"].items():
            eb = row["error_buckets"]
            lines.append(
                f"| `{exp_id}` | {row['n_tasks']} | {row['n_steps_paired']} | "
                f"{_fmt(row['step_kappa_3tier'])} | {_fmt(row['step_kappa_binary'])} | "
                f"{_fmt(row['overall_score_mae'])} | {_fmt(row['overall_score_bias'])} | "
                f"{eb['false_credit']}/{eb['false_zero']} | **{row['gate_status']}** |"
            )
    return "\n".join(lines) + "\n"


def load_shadow_audits_from_sqlite(db_path: Path) -> list[dict[str, Any]]:
    """Load strictly committed full internal QA audits from shadow_qa_audits (read-only)."""
    if not db_path.is_file():
        return []
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_qa_audits'"
        ).fetchone()
        if not has_table:
            return []
        rows = conn.execute(
            """
            SELECT task_id, protocol_id, video_path, auto_snapshot, teacher_evaluation, audited_at
            FROM shadow_qa_audits
            ORDER BY audited_at ASC, task_id ASC
            """
        ).fetchall()
        pairs: list[dict[str, Any]] = []
        for row in rows:
            try:
                auto_eval = json.loads(row["auto_snapshot"])
                teacher_eval = json.loads(row["teacher_evaluation"])
            except (TypeError, ValueError):
                continue
            if isinstance(auto_eval, dict) and isinstance(teacher_eval, dict):
                pairs.append(
                    {
                        "taskId": row["task_id"],
                        "protocolId": row["protocol_id"],
                        "videoPath": row["video_path"],
                        "auditedAt": row["audited_at"],
                        "auto": auto_eval,
                        "teacher": teacher_eval,
                    }
                )
        return pairs
    finally:
        conn.close()


def export_gold_sets(
    pairs: list[dict[str, Any]],
    report: dict[str, Any],
    gold_dir: Path,
) -> list[Path]:
    """Write per-experiment gold-set QA summaries compatible with verify_release_gate.py."""
    valid_cohort = filter_and_deduplicate_valid_pairs(pairs)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in valid_cohort:
        exp_id = str(item["auto"].get("protocolId") or item["teacher"].get("protocolId") or "unknown")
        grouped[exp_id].append(item)

    gold_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for exp_id, metrics in sorted(report.get("by_experiment", {}).items()):
        items = grouped.get(exp_id, [])
        if not metrics:
            continue
        samples = [
            {
                "taskId": it.get("taskId"),
                "videoPath": it.get("videoPath"),
                "autoOverallScore": it["auto"].get("overallScore"),
                "teacherOverallScore": it["teacher"].get("overallScore"),
            }
            for it in items
        ]
        payload = {
            "experiment": exp_id,
            "reviewed_tasks": metrics["n_tasks"],
            "unique_videos": metrics["n_unique_videos"],
            "n_valid_paired_tasks": metrics["n_valid_paired_tasks"],
            "n_steps_paired": metrics["n_steps_paired"],
            "kappa_3tier": metrics["step_kappa_3tier"],
            "kappa_binary": metrics["step_kappa_binary"],
            "overall_mae": metrics["overall_score_mae"],
            "overall_bias": metrics["overall_score_bias"],
            "error_buckets": metrics["error_buckets"],
            "gate_status": metrics["gate_status"],
            "samples": samples,
        }
        out_path = gold_dir / f"{exp_id}.json"
        tmp_path = gold_dir / f"{exp_id}.{hash(out_path) & 0xFFFF:04x}.tmp"
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(out_path)
        written.append(out_path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to analysis-tasks.sqlite3")
    ap.add_argument("--json", type=Path, default=None, help="Internal QA pairs JSON file (isolates from legacy reviews)")
    ap.add_argument("--from-shadow-audits", action="store_true", help="Load committed full internal QA audits from shadow_qa_audits")
    ap.add_argument("--include-sqlite-reviews", action="store_true", help="Explicitly merge legacy analysis_task_reviews")
    ap.add_argument("--out-json", type=Path, default=ROOT / "output/teacher-agreement/report.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "output/teacher-agreement/DASHBOARD.md")
    ap.add_argument(
        "--write-gold-dir",
        type=Path,
        default=None,
        help="Optional directory to emit per-experiment gold JSONs for verify_release_gate.py",
    )
    ap.add_argument("--min-tasks", type=int, default=10)
    ap.add_argument("--kappa-gate", type=float, default=0.70)
    ap.add_argument("--mae-gate", type=float, default=8.0)
    args = ap.parse_args()

    pairs: list[dict[str, Any]] = []
    if args.from_shadow_audits:
        pairs.extend(load_shadow_audits_from_sqlite(args.db))
    if args.json and args.json.is_file():
        extra = json.loads(args.json.read_text(encoding="utf-8"))
        if isinstance(extra, list):
            pairs.extend(extra)
    if args.include_sqlite_reviews or (not args.from_shadow_audits and args.json is None):
        pairs.extend(load_pairs_from_sqlite(args.db))

    report = evaluate_pairs(
        pairs,
        min_tasks_for_gate=args.min_tasks,
        kappa_gate=args.kappa_gate,
        mae_gate=args.mae_gate,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_gold_dir is not None:
        export_gold_sets(pairs, report, args.write_gold_dir)
    md = render_markdown(report)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
