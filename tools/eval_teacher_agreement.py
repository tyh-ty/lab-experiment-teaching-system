"""Evaluate agreement between automatic model scoring and teacher reviews (Cohen's kappa & MAE).

Reads paired raw auto-evaluations (`analysis_tasks.result_path`) and teacher-reviewed evaluations
(`analysis_task_reviews.evaluation`) directly from SQLite (or from a JSON pairs file), computes
step-level Cohen's kappa (3-tier: zero/partial/full & binary pass/fail), overall score MAE, bias,
error buckets, and writes both JSON and Markdown dashboards.
"""

from __future__ import annotations

import argparse
import json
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
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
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


def evaluate_pairs(
    pairs: list[dict[str, Any]],
    *,
    min_tasks_for_gate: int = 10,
    kappa_gate: float = 0.70,
    mae_gate: float = 8.0,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pairs:
        exp_id = str(item["auto"].get("protocolId") or item["teacher"].get("protocolId") or "unknown")
        grouped[exp_id].append(item)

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
            a_ov = it["auto"].get("overallScore")
            t_ov = it["teacher"].get("overallScore")
            if isinstance(a_ov, (int, float)) and isinstance(t_ov, (int, float)):
                diff = float(a_ov) - float(t_ov)
                overall_abs_err.append(abs(diff))
                overall_signed_err.append(diff)

            a_steps = {s["id"]: s for s in it["auto"].get("steps", []) if isinstance(s, dict)}
            for ts in it["teacher"].get("steps", []):
                if not isinstance(ts, dict):
                    continue
                sid = ts.get("id")
                a_step = a_steps.get(sid)
                if not a_step:
                    continue
                if a_step.get("status") == "teacher_confirm":
                    teacher_confirm_steps += 1
                    continue
                a_sc = a_step.get("score")
                t_sc = ts.get("score")
                mx = float(ts.get("maxScore") or a_step.get("maxScore") or 0.0)
                if not (isinstance(a_sc, (int, float)) and isinstance(t_sc, (int, float)) and mx > 0):
                    continue
                a_sc_f, t_sc_f = float(a_sc), float(t_sc)
                step_abs_err.append(abs(a_sc_f - t_sc_f))
                if abs(a_sc_f - t_sc_f) < 1e-6:
                    exact_matches += 1
                ta = _step_tier(a_sc_f, mx)
                tt = _step_tier(t_sc_f, mx)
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

        n_tasks = len(items)
        n_steps = len(tier_auto)
        k_tier = cohens_kappa(tier_auto, tier_teacher, ("zero", "partial", "full"))
        k_bin = cohens_kappa(bin_auto, bin_teacher, ("fail", "pass"))
        mae_overall = (sum(overall_abs_err) / len(overall_abs_err)) if overall_abs_err else None
        bias_overall = (sum(overall_signed_err) / len(overall_signed_err)) if overall_signed_err else None
        mae_step = (sum(step_abs_err) / len(step_abs_err)) if step_abs_err else None
        exact_rate = (exact_matches / n_steps) if n_steps else None

        if n_tasks < min_tasks_for_gate or k_tier is None or mae_overall is None:
            gate_status = "INSUFFICIENT_DATA"
        elif k_tier >= kappa_gate and mae_overall <= mae_gate:
            gate_status = "READY_AUTO"
        else:
            gate_status = "ASSISTED_MANUAL"

        return {
            "n_tasks": n_tasks,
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
        "overall": _summarize(pairs),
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


def export_gold_sets(
    pairs: list[dict[str, Any]],
    report: dict[str, Any],
    gold_dir: Path,
) -> list[Path]:
    """Write per-experiment gold-set QA summaries compatible with verify_release_gate.py."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in pairs:
        exp_id = str(item["auto"].get("protocolId") or item["teacher"].get("protocolId") or "unknown")
        grouped[exp_id].append(item)

    gold_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for exp_id, items in sorted(grouped.items()):
        metrics = report.get("by_experiment", {}).get(exp_id)
        if not metrics or metrics.get("n_tasks", 0) <= 0:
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
            "kappa_3tier": metrics["step_kappa_3tier"],
            "kappa_binary": metrics["step_kappa_binary"],
            "overall_mae": metrics["overall_score_mae"],
            "overall_bias": metrics["overall_score_bias"],
            "error_buckets": metrics["error_buckets"],
            "gate_status": metrics["gate_status"],
            "samples": samples,
        }
        out_path = gold_dir / f"{exp_id}.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(out_path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to analysis-tasks.sqlite3")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON file containing [{auto, teacher}, ...] pairs")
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

    pairs = load_pairs_from_sqlite(args.db)
    if args.json and args.json.is_file():
        extra = json.loads(args.json.read_text(encoding="utf-8"))
        if isinstance(extra, list):
            pairs.extend(extra)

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
