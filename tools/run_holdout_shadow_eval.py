"""Run the real production analysis pipeline over held-out Tier-1 videos and populate shadow QA logs.

Executes the exact production path (`experiment_api.run_protocol_analysis()` ->
`experiment_inference.observer_for()` -> `evaluate_experiment()` -> calibrated
`quality_proxies.py` -> `shadow_scoring_logs`) using the exact `LAB_*` defaults from
`start-demo.cmd`, persisted into an isolated QA SQLite database with full resume support.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "backend", ROOT / "tools", ROOT / "ml"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from analysis_tasks import AnalysisTaskStore  # noqa: E402
from experiment_api import run_protocol_analysis  # noqa: E402
from experiment_evaluation import build_protocol  # noqa: E402
import export_shadow_audit_batch as esab  # noqa: E402
import verify_release_gate as vrg  # noqa: E402

DEFAULT_EXPERIMENTS = ("mechanics", "microscope", "titration", "dna")
DEFAULT_OUT_DIR = ROOT / "output/qa-holdout-eval"
DEFAULT_BLIND_BATCH_DIR = ROOT / "output/qa-blind-batches"


def _apply_start_demo_env() -> dict[str, str]:
    parsed = vrg.parse_start_demo_env()
    applied: dict[str, str] = {}
    for k, v in parsed.items():
        if k not in os.environ:
            os.environ[k] = v
        applied[k] = os.environ[k]
    return applied


def _load_holdout_items(exp_id: str, blind_batch_dir: Path, limit: int) -> list[dict[str, Any]]:
    form_path = blind_batch_dir / exp_id / "blind_form.json"
    if not form_path.is_file():
        raise FileNotFoundError(f"Missing blind form for {exp_id}: {form_path}")
    payload = json.loads(form_path.read_text(encoding="utf-8"))
    items = payload.get("items", [])
    return items[:limit] if limit > 0 else items


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), p)), 2)


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# 4 大核心实验真实留出视频端到端实测与影子落库报告",
        "",
        f"- **生成时间**：`{summary['generatedAt']}`",
        f"- **独立 QA 库**：`{summary['dbPath']}`",
        f"- **总视频数**：**{summary['totalVideos']}**（成功 `{summary['completedCount']}` / 失败 `{summary['errorCount']}` / 崩溃率 `{summary['errorRate']*100:.2f}%`）",
        "",
        "## 分实验汇总",
        "",
        "| 实验 ID | 已完成 | 失败 | 均分 | 最低分 / 最高分 | 单视频耗时 P50 / P95 (s) | 质量代理衰减 | 质量代理低分告警 |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |",
    ]
    for exp_id, stats in summary["byExperiment"].items():
        sc_range = (
            f"{stats['minScore']} / {stats['maxScore']}"
            if stats["minScore"] is not None
            else "—"
        )
        lat_str = (
            f"{stats['latencyP50s']} / {stats['latencyP95s']}"
            if stats["latencyP50s"] is not None
            else "—"
        )
        avg_str = f"{stats['avgScore']:.1f}" if stats["avgScore"] is not None else "—"
        lines.append(
            f"| `{exp_id}` | {stats['completed']} | {stats['errors']} | {avg_str} | "
            f"{sc_range} | {lat_str} | {stats['attenuated']} | {stats['alerted']} |"
        )

    lines += [
        "",
        "## 逐视频实测明细",
        "",
        "| 实验 | 视频 ID | 时长(s) | 推理耗时(s) | 总分 | 模型路由 | 质量代理 | 状态 |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :---: |",
    ]
    for r in summary["records"]:
        dur = f"{r['durationSeconds']:.1f}" if r.get("durationSeconds") is not None else "—"
        lat = f"{r['elapsedSeconds']:.1f}" if r.get("elapsedSeconds") is not None else "—"
        score = str(r["overallScore"]) if r.get("overallScore") is not None else "—"
        qp = r.get("qualityProxySummary") or "—"
        lines.append(
            f"| `{r['experiment']}` | `{r['videoId']}` | {dur} | {lat} | {score} | `{r.get('modelVersion') or '—'}` | {qp} | **{r['status']}** |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--experiments",
        type=str,
        default=",".join(DEFAULT_EXPERIMENTS),
        help="Comma-separated experiment IDs",
    )
    ap.add_argument("--limit-per-exp", type=int, default=10, help="Max holdout videos per experiment")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--blind-batch-dir", type=Path, default=DEFAULT_BLIND_BATCH_DIR)
    ap.add_argument("--force-rerun", action="store_true", help="Re-run even if task is already completed in QA DB")
    args = ap.parse_args()

    applied_env = _apply_start_demo_env()
    print("[Env] Applied start-demo.cmd routing:", json.dumps(applied_env, ensure_ascii=False), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "qa_tasks.sqlite3"
    store = AnalysisTaskStore(db_path)

    experiments = [e.strip() for e in args.experiments.split(",") if e.strip()]
    records: list[dict[str, Any]] = []
    by_exp_records: dict[str, list[dict[str, Any]]] = {e: [] for e in experiments}

    for exp_id in experiments:
        proto = build_protocol(exp_id)
        items = _load_holdout_items(exp_id, args.blind_batch_dir, args.limit_per_exp)
        print(f"\n=== [{exp_id}] Running {len(items)} held-out real videos ===", flush=True)
        for idx, item in enumerate(items, start=1):
            task_id = str(item["taskId"])
            video_path = str(item["videoPath"])
            video_id = str(item["videoId"])
            dur_s = item.get("durationSeconds")

            existing = store.get(task_id)
            existing_shadow = next(
                (r for r in store.list_shadow_records(protocol_id=exp_id, limit=500) if r["taskId"] == task_id),
                None,
            )
            elapsed_s: float | None = None
            resumed = False

            if (
                not args.force_rerun
                and existing
                and existing.get("status") == "completed"
                and existing_shadow is not None
                and str(existing.get("videoPath") or existing_shadow.get("videoPath") or "") == video_path
            ):
                resumed = True
                task = existing
            else:
                if existing is not None:
                    # Clean prior incomplete/forced task row so create() succeeds cleanly.
                    with store._connection() as conn:
                        conn.execute("DELETE FROM analysis_tasks WHERE task_id = ?", (task_id,))
                        conn.execute("DELETE FROM shadow_scoring_logs WHERE task_id = ?", (task_id,))
                store.create(task_id, video_path=video_path, message="QA holdout eval queued", protocol=proto)
                t0 = time.perf_counter()
                run_protocol_analysis(store, task_id, video_path, proto)
                elapsed_s = round(time.perf_counter() - t0, 2)
                task = store.get(task_id)
                existing_shadow = next(
                    (r for r in store.list_shadow_records(protocol_id=exp_id, limit=500) if r["taskId"] == task_id),
                    None,
                )

            status = task["status"] if task else "missing"
            res = (task.get("result") or {}) if task else {}
            ev = res.get("experimentEvaluation") or {}
            model_info = ev.get("modelInfo") or {}
            model_ver = str(model_info.get("version") or model_info.get("mode") or model_info.get("modelId") or "")
            overall_score = ev.get("overallScore")

            qp_parts = []
            for st in ev.get("steps", []):
                qp = st.get("qualityProxy")
                if isinstance(qp, dict):
                    tag = "ATTENUATED" if qp.get("attenuated") else "ok"
                    qp_parts.append(f"{st['id']}:{qp.get('score')}({tag})")
            qp_summary = ", ".join(qp_parts) if qp_parts else None

            rec = {
                "experiment": exp_id,
                "taskId": task_id,
                "videoId": video_id,
                "videoPath": video_path,
                "durationSeconds": dur_s,
                "elapsedSeconds": elapsed_s,
                "resumed": resumed,
                "status": status,
                "overallScore": overall_score,
                "requiresReview": ev.get("requiresReview"),
                "modelVersion": model_ver,
                "modelError": model_info.get("error"),
                "qualityAttenuated": bool(existing_shadow["qualityAttenuated"]) if existing_shadow else False,
                "qualityAlert": bool(existing_shadow["qualityAlert"]) if existing_shadow else False,
                "minQualityProxyScore": existing_shadow["minQualityProxyScore"] if existing_shadow else None,
                "qualityProxySummary": qp_summary,
                "shadowRecorded": existing_shadow is not None,
            }
            records.append(rec)
            by_exp_records[exp_id].append(rec)
            flag = "CACHED" if resumed else f"{elapsed_s:.1f}s"
            print(
                f"  [{idx}/{len(items)}] {exp_id}/{video_id} | {status} | score={overall_score} | "
                f"time={flag} | model={model_ver} | qp={qp_summary or '-'}",
                flush=True,
            )

    by_exp_summary: dict[str, Any] = {}
    for exp_id, recs in by_exp_records.items():
        completed = [
            r for r in recs
            if r["status"] == "completed" and not r.get("modelError") and r.get("shadowRecorded")
        ]
        errors = [
            r for r in recs
            if r["status"] != "completed" or r.get("modelError") or not r.get("shadowRecorded")
        ]
        scores = [float(r["overallScore"]) for r in completed if isinstance(r["overallScore"], (int, float))]
        lats = [float(r["elapsedSeconds"]) for r in completed if isinstance(r["elapsedSeconds"], (int, float))]
        by_exp_summary[exp_id] = {
            "total": len(recs),
            "completed": len(completed),
            "errors": len(errors),
            "avgScore": round(sum(scores) / len(scores), 2) if scores else None,
            "minScore": int(min(scores)) if scores else None,
            "maxScore": int(max(scores)) if scores else None,
            "latencyP50s": _pct(lats, 50),
            "latencyP95s": _pct(lats, 95),
            "attenuated": sum(1 for r in completed if r["qualityAttenuated"]),
            "alerted": sum(1 for r in completed if r["qualityAlert"]),
        }

    total_v = len(records)
    err_v = sum(s["errors"] for s in by_exp_summary.values())
    summary = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dbPath": str(db_path),
        "env": applied_env,
        "totalVideos": total_v,
        "completedCount": total_v - err_v,
        "errorCount": err_v,
        "errorRate": round(err_v / max(1, total_v), 4),
        "shadowSummary": store.summarize_shadow_scoring(),
        "byExperiment": by_exp_summary,
        "records": records,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_report(summary)
    (args.out_dir / "REPORT.md").write_text(md, encoding="utf-8")

    # Export strictly blind shadow audit batch scoped ONLY to this run's task IDs,
    # physically separated from score reports & internal manifest sidecar.
    run_task_ids = {r["taskId"] for r in records}
    batch = esab.sample_shadow_batch(db_path, per_experiment=max(args.limit_per_exp, 50), unaudited_only=False)
    scoped_items = [it for it in batch["items"] if it["taskId"] in run_task_ids]
    scoped_manifest = {
        tid: meta for tid, meta in batch["auditManifest"].items() if tid in run_task_ids
    }
    auditor_dir = args.out_dir / "blind_for_auditors"
    auditor_dir.mkdir(parents=True, exist_ok=True)
    blind_out = auditor_dir / "blind_audit_batch.json"
    esab._atomic_write_json(
        blind_out,
        {
            "generatedAt": batch["generatedAt"],
            "perExperimentQuota": args.limit_per_exp,
            "blindForm": True,
            "items": scoped_items,
        },
    )
    manifest_out = args.out_dir / "blind_audit_batch.manifest.json"
    esab._atomic_write_json(
        manifest_out,
        {
            "generatedAt": batch["generatedAt"],
            "sourceDb": batch["sourceDb"],
            "experiments": experiments,
            "expectedTaskCount": len(run_task_ids),
            "exportedTaskCount": len(scoped_items),
            "auditManifest": scoped_manifest,
        },
    )
    missing_from_export = len(run_task_ids) - len(scoped_items)
    print(
        f"\n[Done] Wrote {args.out_dir / 'REPORT.md'} and isolated blind batch "
        f"({len(scoped_items)}/{len(run_task_ids)} items) -> {blind_out}",
        flush=True,
    )
    return 0 if (err_v == 0 and missing_from_export == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
