"""Stratified shadow-scoring audit sampler & importer for internal QA gold sets.

Supports the post-v1.0-rc1 no-teacher-review feedback flywheel:
  1. Export: pulls silent shadow-scoring records from `shadow_scoring_logs`, prioritizing
     quality-proxy alert / attenuated videos alongside routine samples per experiment, and
     writes a ready-to-fill internal QA audit batch JSON.
  2. Import: converts a filled internal QA batch into `{taskId, videoPath, auto, teacher}`
     pairs consumable by `tools/eval_teacher_agreement.py --json ... --write-gold-dir ...`
     and marks the audited task IDs in `shadow_scoring_logs`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from analysis_tasks import AnalysisTaskStore  # noqa: E402

DEFAULT_DB = ROOT / "backend/output/analysis-tasks.sqlite3"


def _is_quality_alert(record: dict[str, Any]) -> bool:
    if record.get("qualityAttenuated"):
        return True
    min_score = record.get("minQualityProxyScore")
    return isinstance(min_score, (int, float)) and float(min_score) < 0.60


def _build_audit_item(record: dict[str, Any], *, sampling_reason: str) -> dict[str, Any]:
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    auto_eval = payload.get("autoEvaluation") if isinstance(payload.get("autoEvaluation"), dict) else {}
    steps = auto_eval.get("steps") if isinstance(auto_eval.get("steps"), list) else []
    teacher_steps = [
        {
            "id": step.get("id"),
            "name": step.get("name"),
            "maxScore": step.get("maxScore"),
            "autoScore": step.get("score"),
            "score": None,
        }
        for step in steps
        if isinstance(step, dict)
    ]
    return {
        "taskId": record["taskId"],
        "protocolId": record["protocolId"],
        "experimentTier": record.get("experimentTier"),
        "videoPath": record.get("videoPath"),
        "createdAt": record.get("createdAt"),
        "samplingReason": sampling_reason,
        "qualityAttenuated": bool(record.get("qualityAttenuated")),
        "minQualityProxyScore": record.get("minQualityProxyScore"),
        "auto": auto_eval,
        "teacher": {
            "protocolId": record["protocolId"],
            "overallScore": None,
            "steps": teacher_steps,
        },
    }


def sample_shadow_batch(
    db_path: Path,
    *,
    per_experiment: int = 10,
    protocol_id: str | None = None,
    unaudited_only: bool = True,
    fetch_limit: int = 2000,
) -> dict[str, Any]:
    """Build a risk-prioritized stratified internal QA batch from shadow_scoring_logs."""
    if not db_path.is_file():
        return {
            "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "sourceDb": str(db_path),
            "perExperimentQuota": per_experiment,
            "items": [],
        }

    store = AnalysisTaskStore(db_path)
    records = store.list_shadow_records(
        protocol_id=protocol_id,
        unaudited_only=unaudited_only,
        limit=fetch_limit,
    )
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["protocolId"])].append(rec)

    quota = max(1, int(per_experiment))
    alert_cap = max(1, math.ceil(quota * 0.5))
    selected: list[dict[str, Any]] = []

    for exp_id in sorted(grouped.keys()):
        pool = grouped[exp_id]
        alerts = [r for r in pool if _is_quality_alert(r)]
        routine = [r for r in pool if not _is_quality_alert(r)]

        chosen_alerts = alerts[: min(len(alerts), alert_cap)]
        rem = quota - len(chosen_alerts)
        chosen_routine = routine[:rem]
        # If routine pool is shorter than remaining quota, backfill with remaining alerts.
        backfill_rem = quota - len(chosen_alerts) - len(chosen_routine)
        extra_alerts = alerts[len(chosen_alerts) : len(chosen_alerts) + max(0, backfill_rem)]

        for rec in chosen_alerts + extra_alerts:
            selected.append(_build_audit_item(rec, sampling_reason="quality_proxy_alert"))
        for rec in chosen_routine:
            selected.append(_build_audit_item(rec, sampling_reason="routine_sample"))

    return {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sourceDb": str(db_path),
        "perExperimentQuota": quota,
        "summary": store.summarize_shadow_scoring(),
        "items": selected,
    }


def convert_audited_batch_to_pairs(
    batch: dict[str, Any],
    *,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Convert filled internal QA audit items into eval_teacher_agreement.py pair dicts."""
    items = batch.get("items") if isinstance(batch, dict) else None
    if not isinstance(items, list):
        return []

    pairs: list[dict[str, Any]] = []
    audited_ids: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        auto = item.get("auto")
        teacher = item.get("teacher")
        if not isinstance(auto, dict) or not isinstance(teacher, dict):
            continue
        t_steps = teacher.get("steps")
        if not isinstance(t_steps, list) or not t_steps:
            continue
        scored_steps = [
            s for s in t_steps if isinstance(s, dict) and isinstance(s.get("score"), (int, float))
        ]
        if len(scored_steps) != len(t_steps):
            # Skip incomplete/unfilled items so partial batches can be audited incrementally.
            continue
        overall = teacher.get("overallScore")
        if not isinstance(overall, (int, float)):
            overall = sum(float(s["score"]) for s in scored_steps)
        normalized_teacher = {
            "protocolId": teacher.get("protocolId") or auto.get("protocolId") or item.get("protocolId"),
            "overallScore": overall,
            "steps": [
                {
                    "id": s.get("id"),
                    "name": s.get("name"),
                    "maxScore": s.get("maxScore"),
                    "score": float(s["score"]),
                }
                for s in scored_steps
            ],
        }
        task_id = item.get("taskId")
        pairs.append(
            {
                "taskId": task_id,
                "videoPath": item.get("videoPath"),
                "samplingReason": item.get("samplingReason"),
                "auto": auto,
                "teacher": normalized_teacher,
            }
        )
        if isinstance(task_id, str) and task_id:
            audited_ids.append(task_id)

    if db_path is not None and db_path.is_file() and audited_ids:
        conn = sqlite3.connect(str(db_path), timeout=10)
        try:
            with conn:
                conn.executemany(
                    "UPDATE shadow_scoring_logs SET audited = 1 WHERE task_id = ?",
                    [(tid,) for tid in audited_ids],
                )
        finally:
            conn.close()

    return pairs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to analysis-tasks.sqlite3")
    ap.add_argument("--protocol-id", type=str, default=None, help="Filter to a single experiment ID")
    ap.add_argument("--per-experiment", type=int, default=10, help="Target sample count per experiment")
    ap.add_argument("--include-audited", action="store_true", help="Include previously audited shadow records")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "output/teacher-agreement/shadow_audit_batch.json",
        help="Destination path for exported batch or converted pairs JSON",
    )
    ap.add_argument(
        "--import-audited",
        type=Path,
        default=None,
        help="Convert a filled audit batch JSON into eval_teacher_agreement.py pairs and mark records audited",
    )
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.import_audited is not None:
        raw = json.loads(args.import_audited.read_text(encoding="utf-8"))
        pairs = convert_audited_batch_to_pairs(raw, db_path=args.db)
        args.out.write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Converted {len(pairs)} audited shadow items -> {args.out}")
        return 0

    batch = sample_shadow_batch(
        args.db,
        per_experiment=args.per_experiment,
        protocol_id=args.protocol_id,
        unaudited_only=not args.include_audited,
    )
    args.out.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(batch['items'])} shadow audit items -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
