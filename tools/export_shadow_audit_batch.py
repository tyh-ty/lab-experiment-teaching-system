"""Read-only stratified shadow-scoring sampler & transactional blind QA importer.

Production-hardened internal QA flywheel:
  1. Export (strictly read-only SQLite, two-phase query): selects only `completed` tasks,
     queries lightweight metadata columns first per protocol to deduplicate by `videoPath`
     and stratify alerts vs routine samples, then fetches `shadow_payload` ONLY for the
     chosen task IDs. Emits a strictly blind audit form (no model scores, no proxy alerts,
     no sampling reason exposed to the auditor) plus a separate internal manifest sidecar.
  2. Import (transactional, version-checked & recoverable): fetches authoritative
     `autoEvaluation` + `snapshot_sha256` ONLY for the batch's `taskIds`, enforces full
     step-ID coverage, finite non-boolean bounds, and exact `_with_totals()` parity
     (rejecting any inconsistent explicit `overallScore`), commits into `shadow_qa_audits`
     with snapshot-version & conflict checks, and atomically writes pairs JSON with a
     unique temp filename (refusing to overwrite the input batch file).
  3. Re-export (`--export-committed`): deterministically rebuilds pairs JSON (including
     `samplingReason` and `snapshotSha256`) from committed `shadow_qa_audits` rows.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any
import uuid

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from analysis_tasks import AnalysisTaskStore  # noqa: E402
from experiment_evaluation import _with_totals  # noqa: E402

DEFAULT_DB = ROOT / "backend/output/analysis-tasks.sqlite3"
DEFAULT_BATCH_OUT = ROOT / "output/teacher-agreement/shadow_audit_batch.json"
DEFAULT_PAIRS_OUT = ROOT / "output/teacher-agreement/shadow_audit_pairs.json"


def _is_finite_score(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _canonical_sha(obj: Any) -> str:
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _dedupe_light_rows(rows: list[sqlite3.Row], seen_videos: set[str]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    for row in rows:
        vpath = row["video_path"]
        if not isinstance(vpath, str) or not vpath.strip():
            # Skip records without an independent video path to preserve gold-set integrity.
            continue
        key = vpath.strip().lower()
        if key in seen_videos:
            continue
        seen_videos.add(key)
        unique.append(dict(row))
    return unique


def _fetch_payloads_by_ids(conn: sqlite3.Connection, task_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not task_ids:
        return {}
    placeholders = ",".join("?" for _ in task_ids)
    rows = conn.execute(
        f"SELECT task_id, shadow_payload FROM shadow_scoring_logs WHERE task_id IN ({placeholders})",
        task_ids,
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        try:
            payload = json.loads(row["shadow_payload"])
        except (TypeError, ValueError):
            payload = {}
        if isinstance(payload, dict):
            out[str(row["task_id"])] = payload
    return out


def _build_blind_audit_item(
    meta: dict[str, Any],
    payload: dict[str, Any],
    *,
    include_auto_hint: bool = False,
) -> dict[str, Any]:
    auto_eval = payload.get("autoEvaluation") if isinstance(payload.get("autoEvaluation"), dict) else {}
    steps = auto_eval.get("steps") if isinstance(auto_eval.get("steps"), list) else []
    snap_sha = meta.get("snapshot_sha256") or payload.get("snapshotSha256") or _canonical_sha(auto_eval)
    teacher_steps = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        entry: dict[str, Any] = {
            "id": step.get("id"),
            "name": step.get("name"),
            "maxScore": step.get("maxScore"),
            "score": None,
        }
        if include_auto_hint:
            entry["autoScore"] = step.get("score")
        teacher_steps.append(entry)

    # Strictly blind form: do NOT leak qualityAttenuated / minQualityProxyScore / samplingReason to auditors.
    item: dict[str, Any] = {
        "taskId": str(meta["task_id"]),
        "protocolId": str(meta["protocol_id"]),
        "videoPath": meta["video_path"],
        "snapshotSha256": snap_sha,
        "blindForm": not include_auto_hint,
        "teacher": {
            "protocolId": str(meta["protocol_id"]),
            "overallScore": None,
            "steps": teacher_steps,
        },
    }
    if include_auto_hint:
        item["auto"] = auto_eval
    return item


def sample_shadow_batch(
    db_path: Path,
    *,
    per_experiment: int = 10,
    protocol_id: str | None = None,
    unaudited_only: bool = True,
    include_auto_hint: bool = False,
) -> dict[str, Any]:
    """Build a strictly read-only, completed-only, per-protocol stratified blind QA batch."""
    quota = max(1, int(per_experiment))
    empty = {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sourceDb": str(db_path),
        "perExperimentQuota": quota,
        "blindForm": not include_auto_hint,
        "inventory": [],
        "items": [],
        "auditManifest": {},
    }
    if not db_path.is_file():
        return empty

    conn = _connect_readonly(db_path)
    try:
        if not _table_exists(conn, "shadow_scoring_logs"):
            return empty

        cols = {row["name"] for row in conn.execute("PRAGMA table_info(shadow_scoring_logs)").fetchall()}
        has_alert_col = "quality_alert" in cols
        has_sha_col = "snapshot_sha256" in cols
        has_qa_table = _table_exists(conn, "shadow_qa_audits")
        has_tasks_table = _table_exists(conn, "analysis_tasks")

        alert_expr = (
            "(s.quality_attenuated = 1 OR s.quality_alert = 1 OR (s.min_quality_proxy_score IS NOT NULL AND s.min_quality_proxy_score < 0.60))"
            if has_alert_col
            else "(s.quality_attenuated = 1 OR (s.min_quality_proxy_score IS NOT NULL AND s.min_quality_proxy_score < 0.60))"
        )
        join_sql = "JOIN analysis_tasks t ON t.task_id = s.task_id" if has_tasks_table else ""
        completed_filter = "AND t.status = 'completed'" if has_tasks_table else ""

        if unaudited_only:
            if has_qa_table:
                qa_cols = {row["name"] for row in conn.execute("PRAGMA table_info(shadow_qa_audits)").fetchall()}
                if "snapshot_sha256" in qa_cols and has_sha_col:
                    audit_filter = (
                        "AND NOT EXISTS (SELECT 1 FROM shadow_qa_audits a "
                        "WHERE a.task_id = s.task_id AND (a.snapshot_sha256 IS NULL OR s.snapshot_sha256 IS NULL OR a.snapshot_sha256 = s.snapshot_sha256))"
                    )
                else:
                    audit_filter = "AND NOT EXISTS (SELECT 1 FROM shadow_qa_audits a WHERE a.task_id = s.task_id)"
            else:
                audit_filter = "AND s.audited = 0"
        else:
            audit_filter = ""

        light_cols = (
            "s.task_id, s.protocol_id, s.experiment_tier, s.video_path, s.quality_attenuated, "
            + ("s.quality_alert, " if has_alert_col else "0 AS quality_alert, ")
            + ("s.snapshot_sha256, " if has_sha_col else "NULL AS snapshot_sha256, ")
            + "s.min_quality_proxy_score, s.created_at"
        )

        if protocol_id:
            protocols = [str(protocol_id)]
        else:
            protocols = [
                str(r["protocol_id"])
                for r in conn.execute(
                    f"SELECT DISTINCT s.protocol_id FROM shadow_scoring_logs s {join_sql} WHERE 1=1 {completed_filter} ORDER BY s.protocol_id ASC"
                ).fetchall()
            ]

        alert_cap = max(1, math.ceil(quota * 0.5))
        chosen_meta: list[tuple[dict[str, Any], str]] = []
        inventory: list[dict[str, Any]] = []

        for exp_id in protocols:
            raw_alerts = conn.execute(
                f"""
                SELECT {light_cols}
                FROM shadow_scoring_logs s {join_sql}
                WHERE s.protocol_id = ? {completed_filter} {audit_filter} AND {alert_expr}
                ORDER BY s.quality_attenuated DESC, s.created_at DESC
                """,
                (exp_id,),
            ).fetchall()
            raw_routine = conn.execute(
                f"""
                SELECT {light_cols}
                FROM shadow_scoring_logs s {join_sql}
                WHERE s.protocol_id = ? {completed_filter} {audit_filter} AND NOT {alert_expr}
                ORDER BY s.created_at DESC
                """,
                (exp_id,),
            ).fetchall()

            seen_videos: set[str] = set()
            alerts = _dedupe_light_rows(raw_alerts, seen_videos)
            routine = _dedupe_light_rows(raw_routine, seen_videos)
            inventory.append(
                {
                    "protocolId": exp_id,
                    "availableUniqueAlerts": len(alerts),
                    "availableUniqueRoutine": len(routine),
                    "availableUniqueTotal": len(alerts) + len(routine),
                }
            )

            chosen_alerts = alerts[: min(len(alerts), alert_cap)]
            rem = quota - len(chosen_alerts)
            chosen_routine = routine[:rem]
            backfill_rem = quota - len(chosen_alerts) - len(chosen_routine)
            extra_alerts = alerts[len(chosen_alerts) : len(chosen_alerts) + max(0, backfill_rem)]

            for meta in chosen_alerts + extra_alerts:
                chosen_meta.append((meta, "quality_proxy_alert"))
            for meta in chosen_routine:
                chosen_meta.append((meta, "routine_sample"))

        # Phase 2: fetch shadow_payload ONLY for the selected task IDs (avoids full-table parsing).
        payload_map = _fetch_payloads_by_ids(conn, [str(m["task_id"]) for m, _ in chosen_meta])
        items: list[dict[str, Any]] = []
        audit_manifest: dict[str, dict[str, Any]] = {}
        for meta, reason in chosen_meta:
            tid = str(meta["task_id"])
            payload = payload_map.get(tid, {})
            item = _build_blind_audit_item(meta, payload, include_auto_hint=include_auto_hint)
            items.append(item)
            audit_manifest[tid] = {
                "protocolId": str(meta["protocol_id"]),
                "videoPath": meta["video_path"],
                "snapshotSha256": item["snapshotSha256"],
                "samplingReason": reason,
                "qualityAttenuated": bool(meta["quality_attenuated"]),
                "qualityAlert": bool(meta["quality_alert"]) or bool(meta["quality_attenuated"]) or (
                    isinstance(meta["min_quality_proxy_score"], (int, float))
                    and float(meta["min_quality_proxy_score"]) < 0.60
                ),
                "minQualityProxyScore": meta["min_quality_proxy_score"],
            }
        # Deterministically shuffle items by hash(taskId) so auditors cannot infer alert vs routine order.
        items.sort(key=lambda it: hashlib.sha256(str(it["taskId"]).encode("utf-8")).hexdigest())
    finally:
        conn.close()

    return {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sourceDb": str(db_path),
        "perExperimentQuota": quota,
        "blindForm": not include_auto_hint,
        "inventory": inventory,
        "items": items,
        "auditManifest": audit_manifest,
    }


def _load_authoritative_shadows_for_ids(db_path: Path, task_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not db_path.is_file() or not task_ids:
        return {}
    conn = _connect_readonly(db_path)
    try:
        if not _table_exists(conn, "shadow_scoring_logs"):
            return {}
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(shadow_scoring_logs)").fetchall()}
        sha_col = "snapshot_sha256" if "snapshot_sha256" in cols else "NULL AS snapshot_sha256"
        placeholders = ",".join("?" for _ in task_ids)
        rows = conn.execute(
            f"SELECT task_id, protocol_id, video_path, {sha_col}, shadow_payload FROM shadow_scoring_logs WHERE task_id IN ({placeholders})",
            task_ids,
        ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                payload = json.loads(row["shadow_payload"])
            except (TypeError, ValueError):
                continue
            auto_eval = payload.get("autoEvaluation")
            if isinstance(auto_eval, dict):
                snap_sha = row["snapshot_sha256"] or payload.get("snapshotSha256") or _canonical_sha(auto_eval)
                out[str(row["task_id"])] = {
                    "protocolId": str(row["protocol_id"]),
                    "videoPath": row["video_path"],
                    "snapshotSha256": str(snap_sha),
                    "auto": auto_eval,
                }
        return out
    finally:
        conn.close()


def _validate_and_normalize_teacher_eval(
    auto_eval: dict[str, Any],
    teacher_raw: dict[str, Any],
    *,
    task_id: str,
) -> dict[str, Any] | None:
    """Validate completeness, step IDs, finite bounds and exact production `_with_totals()` parity."""
    auth_steps = [s for s in auto_eval.get("steps", []) if isinstance(s, dict) and s.get("id")]
    if not auth_steps:
        raise ValueError(f"{task_id}: authoritative auto evaluation has no steps")
    auth_by_id = {str(s["id"]): s for s in auth_steps}

    t_steps = teacher_raw.get("steps")
    if not isinstance(t_steps, list) or not t_steps:
        raise ValueError(f"{task_id}: teacher.steps must be a non-empty list")

    if all(isinstance(s, dict) and s.get("score") is None for s in t_steps):
        return None

    seen_ids: set[str] = set()
    scored_by_id: dict[str, float] = {}
    for entry in t_steps:
        if not isinstance(entry, dict):
            raise ValueError(f"{task_id}: invalid teacher step entry")
        sid = entry.get("id")
        if not isinstance(sid, str) or sid not in auth_by_id:
            raise ValueError(f"{task_id}: unknown step id {sid!r}")
        if sid in seen_ids:
            raise ValueError(f"{task_id}: duplicate step id {sid!r}")
        seen_ids.add(sid)

        raw_score = entry.get("score")
        if raw_score is None:
            raise ValueError(f"{task_id}: partially filled audit (missing score for step {sid!r})")
        if not _is_finite_score(raw_score):
            raise ValueError(f"{task_id}: non-numeric/boolean score {raw_score!r} for step {sid!r}")

        max_score = float(auth_by_id[sid]["maxScore"])
        score_val = float(raw_score)
        if not (0.0 <= score_val <= max_score):
            raise ValueError(
                f"{task_id}: score {score_val} out of bounds [0, {max_score}] for step {sid!r}"
            )
        scored_by_id[sid] = round(score_val, 2)

    missing_ids = sorted(set(auth_by_id.keys()) - seen_ids)
    if missing_ids:
        raise ValueError(f"{task_id}: missing required steps {missing_ids}")

    teacher_eval = copy.deepcopy(auto_eval)
    for step in teacher_eval["steps"]:
        sid = str(step["id"])
        step["score"] = scored_by_id[sid]
        step["status"] = "reviewed"
    teacher_eval["requiresReview"] = False
    teacher_eval = _with_totals(teacher_eval)

    # Reject any explicit overallScore that contradicts production `_with_totals()`.
    explicit_overall = teacher_raw.get("overallScore")
    if explicit_overall is not None:
        if not _is_finite_score(explicit_overall):
            raise ValueError(f"{task_id}: invalid overallScore {explicit_overall!r}")
        expected_overall = float(teacher_eval["overallScore"])
        if abs(float(explicit_overall) - expected_overall) > 1e-6:
            raise ValueError(
                f"{task_id}: explicit overallScore {explicit_overall} does not match production total {expected_overall}"
            )

    return teacher_eval


def convert_audited_batch_to_pairs(
    batch: dict[str, Any],
    *,
    db_path: Path | None = None,
    manifest: dict[str, Any] | None = None,
    force_overwrite: bool = False,
    allow_untrusted_auto: bool = False,
) -> list[dict[str, Any]]:
    """Validate filled audit items against authoritative snapshots, commit transactionally, and return pairs."""
    items = batch.get("items") if isinstance(batch, dict) else None
    if not isinstance(items, list):
        raise ValueError("audit batch must contain an 'items' list")

    effective_manifest = (
        manifest
        if isinstance(manifest, dict)
        else (batch.get("auditManifest") if isinstance(batch.get("auditManifest"), dict) else {})
    )

    task_ids: list[str] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"item[{idx}] must be an object")
        tid = item.get("taskId")
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError(f"item[{idx}] missing valid taskId")
        tid = tid.strip()
        if tid in seen_ids:
            raise ValueError(f"duplicate taskId {tid!r} in audit batch")
        seen_ids.add(tid)
        task_ids.append(tid)

    auth_map = _load_authoritative_shadows_for_ids(db_path, task_ids) if db_path is not None else {}
    validated: list[dict[str, Any]] = []

    for item in items:
        task_id = str(item["taskId"]).strip()
        teacher_raw = item.get("teacher")
        if not isinstance(teacher_raw, dict):
            raise ValueError(f"{task_id}: missing teacher object")

        if task_id in auth_map:
            auth_entry = auth_map[task_id]
            auto_eval = auth_entry["auto"]
            protocol_id = auth_entry["protocolId"]
            video_path = auth_entry["videoPath"]
            auth_sha = auth_entry["snapshotSha256"]
        elif allow_untrusted_auto and isinstance(item.get("auto"), dict):
            auto_eval = item["auto"]
            protocol_id = str(auto_eval.get("protocolId") or item.get("protocolId") or "unknown")
            video_path = item.get("videoPath")
            auth_sha = item.get("snapshotSha256") or _canonical_sha(auto_eval)
        else:
            raise ValueError(
                f"{task_id}: authoritative shadow snapshot not found in database {db_path}"
            )

        form_sha = item.get("snapshotSha256")
        if form_sha is not None and str(form_sha) != str(auth_sha):
            raise ValueError(
                f"{task_id}: stale audit snapshot ({form_sha} != current {auth_sha})"
            )

        teacher_proto = teacher_raw.get("protocolId")
        if teacher_proto is not None and str(teacher_proto) != protocol_id:
            raise ValueError(
                f"{task_id}: protocol mismatch (teacher={teacher_proto!r} vs shadow={protocol_id!r})"
            )

        normalized_teacher = _validate_and_normalize_teacher_eval(
            auto_eval, teacher_raw, task_id=task_id
        )
        if normalized_teacher is None:
            continue

        manifest_entry = effective_manifest.get(task_id) if isinstance(effective_manifest, dict) else None
        sampling_reason = (
            manifest_entry.get("samplingReason")
            if isinstance(manifest_entry, dict) and manifest_entry.get("samplingReason")
            else item.get("samplingReason")
        )
        validated.append(
            {
                "taskId": task_id,
                "protocolId": protocol_id,
                "videoPath": video_path,
                "snapshotSha256": str(auth_sha),
                "samplingReason": sampling_reason,
                "auto": auto_eval,
                "teacher": normalized_teacher,
            }
        )

    if db_path is not None and validated:
        store = AnalysisTaskStore(db_path)
        store.commit_shadow_qa_audits(
            validated, source="batch_import", force_overwrite=force_overwrite
        )

    return validated


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _manifest_sidecar_path(batch_path: Path) -> Path:
    return batch_path.with_suffix(".manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to analysis-tasks.sqlite3")
    ap.add_argument("--protocol-id", type=str, default=None, help="Filter to a single experiment ID")
    ap.add_argument("--per-experiment", type=int, default=10, help="Target sample count per experiment")
    ap.add_argument("--include-audited", action="store_true", help="Include previously audited shadow records")
    ap.add_argument(
        "--include-auto-hint",
        action="store_true",
        help="Include autoEvaluation/autoScore in exported batch (disabled by default for blind auditing)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination JSON path (defaults differ between export vs import to prevent clobbering)",
    )
    ap.add_argument(
        "--import-audited",
        type=Path,
        default=None,
        help="Validate and commit a filled audit batch into shadow_qa_audits, then write pairs JSON",
    )
    ap.add_argument(
        "--force-overwrite",
        action="store_true",
        help="Allow replacing an already committed conflicting QA audit",
    )
    ap.add_argument(
        "--export-committed",
        action="store_true",
        help="Re-export all committed shadow_qa_audits rows into eval_teacher_agreement.py pairs JSON",
    )
    args = ap.parse_args()

    if args.import_audited is not None:
        out_path = args.out or DEFAULT_PAIRS_OUT
        if out_path.resolve() == args.import_audited.resolve():
            raise ValueError(
                f"Refusing to overwrite input audit batch {args.import_audited}; specify a separate --out path"
            )
        raw = json.loads(args.import_audited.read_text(encoding="utf-8"))
        sidecar = _manifest_sidecar_path(args.import_audited)
        manifest = None
        if sidecar.is_file():
            try:
                sc_data = json.loads(sidecar.read_text(encoding="utf-8"))
                manifest = sc_data.get("auditManifest") if isinstance(sc_data, dict) else None
            except (OSError, ValueError):
                manifest = None
        pairs = convert_audited_batch_to_pairs(
            raw,
            db_path=args.db,
            manifest=manifest,
            force_overwrite=args.force_overwrite,
        )
        _atomic_write_json(out_path, pairs)
        print(f"Committed & exported {len(pairs)} audited shadow items -> {out_path}")
        return 0

    if args.export_committed:
        out_path = args.out or DEFAULT_PAIRS_OUT
        store = AnalysisTaskStore(args.db)
        pairs = store.export_committed_shadow_qa_pairs(protocol_id=args.protocol_id)
        _atomic_write_json(out_path, pairs)
        print(f"Re-exported {len(pairs)} committed shadow QA pairs -> {out_path}")
        return 0

    out_path = args.out or DEFAULT_BATCH_OUT
    batch = sample_shadow_batch(
        args.db,
        per_experiment=args.per_experiment,
        protocol_id=args.protocol_id,
        unaudited_only=not args.include_audited,
        include_auto_hint=args.include_auto_hint,
    )
    # Write clean blind form (excluding both auditManifest AND inventory alert/routine counts) for auditors.
    manifest_payload = {
        "generatedAt": batch["generatedAt"],
        "sourceDb": batch["sourceDb"],
        "inventory": batch["inventory"],
        "auditManifest": batch["auditManifest"],
    }
    blind_form_payload = {
        k: v for k, v in batch.items() if k not in ("auditManifest", "inventory")
    }
    _atomic_write_json(out_path, blind_form_payload)
    _atomic_write_json(_manifest_sidecar_path(out_path), manifest_payload)
    print(f"Exported {len(batch['items'])} blind shadow audit items -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
