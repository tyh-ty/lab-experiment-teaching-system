"""Durable task metadata and JSON results for the single Flask server process.

Construct once per server; call interrupt_incomplete once at startup. Each
operation owns its SQLite connection. Results stay in sidecar files so large
payloads do not inflate the metadata database. Back up this whole directory.
"""

from contextlib import contextmanager
import atexit
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl


_UNSET = object()
_TERMINAL = {"completed", "error", "interrupted"}
MAX_AUTO_REQUEUE = 1


class InstanceAlreadyRunningError(RuntimeError):
    """Raised when another backend process already holds the task-store lock."""


class SingleInstanceLock:
    """OS-enforced single-instance file lock; PID is stored for diagnostics only."""

    def __init__(self, lock_path):
        self.lock_path = Path(lock_path).resolve()
        self._handle = None

    @property
    def locked(self) -> bool:
        return self._handle is not None

    def acquire(self) -> None:
        if self._handle is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_path.open("a+b")
        try:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            pid_hint = "unknown"
            try:
                # Byte 0 is locked; PID is stored starting at byte 1 so readers on Windows can inspect it.
                handle.seek(1)
                raw = handle.read(64).decode("utf-8", errors="ignore").strip()
                if raw:
                    pid_hint = raw
            except OSError:
                pass
            handle.close()
            raise InstanceAlreadyRunningError(
                f"任务库已被另一服务进程占用（lock={self.lock_path}, pid={pid_hint}），请勿重复启动多实例"
            ) from exc

        try:
            # Keep byte 0 locked on Windows; write 'L' sentinel at byte 0 and PID from byte 1.
            handle.seek(0)
            handle.truncate(0)
            handle.write(f"L{os.getpid()}\n".encode("utf-8"))
            handle.flush()
            handle.seek(0)
        except OSError:
            pass
        self._handle = handle

    def release(self) -> None:
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        try:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                handle.close()
            except OSError:
                pass


class AnalysisTaskStore:
    def __init__(self, db_path, *, progress_interval=1.0, clock=time.monotonic):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.result_dir = self.db_path.parent / "task-results"
        self.result_dir.mkdir(exist_ok=True)
        self._instance_lock = SingleInstanceLock(self.db_path.with_suffix(".lock"))
        self._lock = threading.RLock()
        self._last_progress_write = {}
        self._failed_writes = {}
        self._interval = progress_interval
        self._clock = clock
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_tasks (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    video_path TEXT,
                    result_path TEXT,
                    protocol_json TEXT,
                    requeue_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(analysis_tasks)").fetchall()
            }
            if "protocol_json" not in existing_cols:
                conn.execute("ALTER TABLE analysis_tasks ADD COLUMN protocol_json TEXT")
            if "requeue_count" not in existing_cols:
                conn.execute(
                    "ALTER TABLE analysis_tasks ADD COLUMN requeue_count INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_task_reviews (
                    task_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    evaluation TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_scoring_logs (
                    task_id TEXT PRIMARY KEY,
                    protocol_id TEXT NOT NULL,
                    experiment_tier TEXT,
                    video_path TEXT,
                    model_id TEXT,
                    overall_score INTEGER,
                    max_score INTEGER,
                    quality_proxy_count INTEGER NOT NULL DEFAULT 0,
                    quality_attenuated INTEGER NOT NULL DEFAULT 0,
                    quality_alert INTEGER NOT NULL DEFAULT 0,
                    min_quality_proxy_score REAL,
                    heuristic_step_count INTEGER NOT NULL DEFAULT 0,
                    snapshot_sha256 TEXT,
                    shadow_payload TEXT NOT NULL,
                    audited INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            shadow_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(shadow_scoring_logs)").fetchall()
            }
            if "quality_alert" not in shadow_cols:
                conn.execute(
                    "ALTER TABLE shadow_scoring_logs ADD COLUMN quality_alert INTEGER NOT NULL DEFAULT 0"
                )
            if "snapshot_sha256" not in shadow_cols:
                conn.execute(
                    "ALTER TABLE shadow_scoring_logs ADD COLUMN snapshot_sha256 TEXT"
                )
            # Idempotent legacy backfill: ensure low-proxy rows carry quality_alert=1 and titration never flags attenuated=1.
            conn.execute("""
                UPDATE shadow_scoring_logs
                SET quality_alert = 1
                WHERE quality_alert = 0
                  AND (quality_attenuated = 1 OR (min_quality_proxy_score IS NOT NULL AND min_quality_proxy_score < 0.60))
            """)
            conn.execute("""
                UPDATE shadow_scoring_logs
                SET quality_attenuated = 0
                WHERE protocol_id = 'titration' AND quality_attenuated = 1
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_shadow_scoring_exp_created
                ON shadow_scoring_logs (protocol_id, audited, quality_alert DESC, created_at DESC)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS shadow_qa_audits (
                    task_id TEXT PRIMARY KEY,
                    protocol_id TEXT NOT NULL,
                    video_path TEXT,
                    snapshot_sha256 TEXT,
                    sampling_reason TEXT,
                    auto_snapshot TEXT NOT NULL,
                    teacher_evaluation TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'batch_import',
                    audited_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            qa_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(shadow_qa_audits)").fetchall()
            }
            if "snapshot_sha256" not in qa_cols:
                conn.execute("ALTER TABLE shadow_qa_audits ADD COLUMN snapshot_sha256 TEXT")
            if "sampling_reason" not in qa_cols:
                conn.execute("ALTER TABLE shadow_qa_audits ADD COLUMN sampling_reason TEXT")
            # Reconcile audited flag against shadow_qa_audits so legacy /review flags cannot exclude unaudited tasks.
            conn.execute("""
                UPDATE shadow_scoring_logs
                SET audited = CASE
                    WHEN EXISTS (
                        SELECT 1 FROM shadow_qa_audits a
                        WHERE a.task_id = shadow_scoring_logs.task_id
                          AND (a.snapshot_sha256 IS NULL OR shadow_scoring_logs.snapshot_sha256 IS NULL
                               OR a.snapshot_sha256 = shadow_scoring_logs.snapshot_sha256)
                    ) THEN 1 ELSE 0 END
            """)

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def acquire_instance_lock(self):
        """Acquire OS-level single-instance lock for this task database."""
        self._instance_lock.acquire()
        atexit.register(self.release_instance_lock)

    def release_instance_lock(self):
        """Release OS-level single-instance lock if held."""
        self._instance_lock.release()

    def interrupt_incomplete(self):
        """Recover metadata, never restart abandoned work or load any models."""
        with self._lock, self._connection() as conn:
            conn.execute("""
                UPDATE analysis_tasks
                SET status = 'interrupted',
                    message = '服务已重启，任务中断，请重新提交视频重试',
                    updated_at = CURRENT_TIMESTAMP
                WHERE status IN ('pending', 'processing')
            """)
            self._last_progress_write.clear()

    def find_recoverable_interrupted(self, *, max_requeue: int = MAX_AUTO_REQUEUE):
        """Return interrupted tasks whose source video_path still exists and requeue budget remains."""
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT task_id, video_path, protocol_json, requeue_count, updated_at
                FROM analysis_tasks
                WHERE status = 'interrupted' AND video_path IS NOT NULL
                ORDER BY updated_at ASC
                """
            ).fetchall()
        recoverable = []
        for row in rows:
            requeue_count = int(row["requeue_count"] or 0)
            if requeue_count >= max_requeue:
                continue
            vpath = row["video_path"]
            if isinstance(vpath, str) and vpath.strip() and Path(vpath).is_file():
                protocol = None
                raw_proto = row["protocol_json"]
                if isinstance(raw_proto, str) and raw_proto.strip():
                    try:
                        parsed = json.loads(raw_proto)
                        if isinstance(parsed, dict):
                            protocol = parsed
                    except ValueError:
                        protocol = None
                recoverable.append(
                    {
                        "taskId": row["task_id"],
                        "videoPath": vpath,
                        "protocol": protocol,
                        "requeueCount": requeue_count,
                        "updatedAt": row["updated_at"],
                    }
                )
        return recoverable

    def requeue_interrupted(
        self,
        task_id,
        *,
        message="服务重启后已自动重新入队，等待继续分析",
        max_requeue: int = MAX_AUTO_REQUEUE,
    ):
        """Transition a single interrupted task back to pending if under the anti-loop requeue cap."""
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                UPDATE analysis_tasks
                SET status = 'pending',
                    progress = 0,
                    message = ?,
                    requeue_count = requeue_count + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE task_id = ? AND status = 'interrupted' AND requeue_count < ?
                """,
                (message, task_id, max_requeue),
            )
            if cur.rowcount == 0:
                conn.execute(
                    """
                    UPDATE analysis_tasks
                    SET message = '服务重启自动恢复已达上限，请手动重新提交视频',
                        updated_at = CURRENT_TIMESTAMP
                    WHERE task_id = ? AND status = 'interrupted' AND requeue_count >= ?
                    """,
                    (task_id, max_requeue),
                )
                return False
            self._last_progress_write.pop(task_id, None)
            return True

    def create(self, task_id, *, message="", video_path=None, protocol=None):
        encoded_protocol = (
            json.dumps(protocol, ensure_ascii=False, allow_nan=False)
            if protocol is not None
            else None
        )
        with self._lock, self._connection() as conn:
            conn.execute("""
                INSERT INTO analysis_tasks (task_id, status, progress, message, video_path, protocol_json)
                VALUES (?, 'pending', 0, ?, ?, ?)
            """, (task_id, message, video_path, encoded_protocol))

    def get(self, task_id):
        with self._lock:
            if task_id in self._failed_writes:
                return dict(self._failed_writes[task_id])
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            review = conn.execute(
                "SELECT revision, evaluation FROM analysis_task_reviews WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            return None
        result = None
        if row["result_path"]:
            # Missing/corrupt files are errors, not silently replaced results.
            with (self.result_dir / row["result_path"]).open(encoding="utf-8") as stream:
                result = json.load(stream)
            if review is not None:
                result["experimentEvaluation"] = json.loads(review["evaluation"])
                result["reviewRevision"] = review["revision"]
        return {"status": row["status"], "progress": row["progress"],
                "message": row["message"], "result": result,
                "videoPath": row["video_path"]}

    def record_failure(self, task_id, message):
        """Keep failures queryable even if SQLite cannot persist the error state."""
        with self._lock:
            self._failed_writes[task_id] = {
                "status": "error", "progress": 0, "result": None,
                "message": message, "videoPath": None,
            }
            for attempt in range(3):
                try:
                    self.update(task_id, status="error", message=message)
                except (sqlite3.Error, OSError):
                    logging.exception("Error-state write failed for %s (attempt %s/3)",
                                      task_id, attempt + 1)
                    if attempt < 2:
                        time.sleep(0.05 * (attempt + 1))
                except (ValueError, KeyError):
                    # Do not replace terminal results or invent a missing task.
                    self._failed_writes.pop(task_id, None)
                    raise
                else:
                    self._failed_writes.pop(task_id, None)
                    return True
            self._failed_writes[task_id]["message"] = (
                f"{message}；错误状态持久化失败，请重试"
            )
            logging.critical("Task %s failed; serving in-memory error after all writes failed", task_id)
            return False

    def save_review(self, task_id, evaluation, *, expected_revision):
        """Store a teacher review separately, rejecting stale simultaneous edits."""
        encoded = json.dumps(evaluation, ensure_ascii=False, allow_nan=False)
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            task = conn.execute("SELECT status FROM analysis_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if task is None:
                raise KeyError(task_id)
            if task["status"] != "completed":
                raise ValueError("Only completed tasks can be reviewed")
            prior = conn.execute("SELECT revision FROM analysis_task_reviews WHERE task_id = ?", (task_id,)).fetchone()
            current = prior["revision"] if prior else 0
            if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or expected_revision != current:
                raise ValueError("Review revision conflict; reload the latest task")
            revision = current + 1
            conn.execute("""
                INSERT INTO analysis_task_reviews (task_id, revision, evaluation) VALUES (?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET revision=excluded.revision,
                    evaluation=excluded.evaluation, updated_at=CURRENT_TIMESTAMP
            """, (task_id, revision, encoded))
        return revision

    def record_shadow_scoring(self, task_id, evaluation, *, video_path=None):
        """Silently persist shadow scoring telemetry & quality proxy signals for internal QA."""
        if not isinstance(evaluation, dict):
            return False
        protocol_id = str(evaluation.get("protocolId") or "unknown")
        experiment_tier = evaluation.get("experimentTier")
        model_info = evaluation.get("modelInfo") if isinstance(evaluation.get("modelInfo"), dict) else {}
        model_id = str(
            model_info.get("modelId")
            or model_info.get("activeModel")
            or model_info.get("model")
            or model_info.get("variant")
            or ""
        ) or None
        overall_score = evaluation.get("overallScore")
        max_score = evaluation.get("maxScore")

        steps = evaluation.get("steps") if isinstance(evaluation.get("steps"), list) else []
        proxy_scores = []
        quality_attenuated = 0
        quality_alert = 0
        heuristic_step_count = 0
        step_summaries = []
        for step in steps:
            if not isinstance(step, dict):
                continue
            if step.get("heuristicOnly"):
                heuristic_step_count += 1
            proxy = step.get("qualityProxy")
            if isinstance(proxy, dict):
                p_score = proxy.get("score")
                if not isinstance(p_score, bool) and isinstance(p_score, (int, float)):
                    proxy_scores.append(float(p_score))
                    if float(p_score) < 0.60:
                        quality_alert = 1
                if proxy.get("attenuated") is True:
                    quality_attenuated = 1
                    quality_alert = 1
            step_summaries.append({
                "id": step.get("id"),
                "name": step.get("name"),
                "score": step.get("score"),
                "maxScore": step.get("maxScore"),
                "status": step.get("status"),
                "heuristicOnly": bool(step.get("heuristicOnly")),
                "qualityProxy": proxy if isinstance(proxy, dict) else None,
            })

        min_proxy = min(proxy_scores) if proxy_scores else None
        canonical_auto = json.dumps(evaluation, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        snapshot_sha = hashlib.sha256(canonical_auto.encode("utf-8")).hexdigest()[:16]
        payload = {
            "taskId": task_id,
            "protocolId": protocol_id,
            "experimentTier": experiment_tier,
            "modelId": model_id,
            "snapshotSha256": snapshot_sha,
            "overallScore": overall_score,
            "maxScore": max_score,
            "stepSummaries": step_summaries,
            "autoEvaluation": evaluation,
        }
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            already_audited = (
                conn.execute(
                    "SELECT 1 FROM shadow_qa_audits WHERE task_id = ? AND (snapshot_sha256 IS NULL OR snapshot_sha256 = ?)",
                    (task_id, snapshot_sha),
                ).fetchone()
                is not None
            )
            conn.execute(
                """
                INSERT INTO shadow_scoring_logs (
                    task_id, protocol_id, experiment_tier, video_path, model_id,
                    overall_score, max_score, quality_proxy_count, quality_attenuated,
                    quality_alert, min_quality_proxy_score, heuristic_step_count,
                    snapshot_sha256, shadow_payload, audited
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    protocol_id=excluded.protocol_id,
                    experiment_tier=excluded.experiment_tier,
                    video_path=excluded.video_path,
                    model_id=excluded.model_id,
                    overall_score=excluded.overall_score,
                    max_score=excluded.max_score,
                    quality_proxy_count=excluded.quality_proxy_count,
                    quality_attenuated=excluded.quality_attenuated,
                    quality_alert=excluded.quality_alert,
                    min_quality_proxy_score=excluded.min_quality_proxy_score,
                    heuristic_step_count=excluded.heuristic_step_count,
                    snapshot_sha256=excluded.snapshot_sha256,
                    shadow_payload=excluded.shadow_payload,
                    audited=excluded.audited
                """,
                (
                    task_id,
                    protocol_id,
                    str(experiment_tier) if experiment_tier else None,
                    str(video_path) if video_path else None,
                    model_id,
                    int(overall_score) if isinstance(overall_score, (int, float)) else None,
                    int(max_score) if isinstance(max_score, (int, float)) else None,
                    len(proxy_scores),
                    quality_attenuated,
                    quality_alert,
                    min_proxy,
                    heuristic_step_count,
                    snapshot_sha,
                    encoded,
                    1 if already_audited else 0,
                ),
            )
        return True

    def commit_shadow_qa_audits(self, audits, *, source="batch_import", force_overwrite=False):
        """Atomically persist validated internal QA audits with snapshot-version & conflict checks."""
        if not audits:
            return 0
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for item in audits:
                tid = str(item["taskId"])
                pid = str(item["protocolId"])
                vpath = item.get("videoPath")
                sampling_reason = item.get("samplingReason")
                canonical_auto = json.dumps(
                    item["auto"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                expected_sha = item.get("snapshotSha256") or hashlib.sha256(
                    canonical_auto.encode("utf-8")
                ).hexdigest()[:16]

                shadow_row = conn.execute(
                    "SELECT snapshot_sha256 FROM shadow_scoring_logs WHERE task_id = ?",
                    (tid,),
                ).fetchone()
                if shadow_row is not None and shadow_row["snapshot_sha256"]:
                    if str(shadow_row["snapshot_sha256"]) != str(expected_sha):
                        raise ValueError(
                            f"{tid}: stale audit snapshot ({expected_sha} != current {shadow_row['snapshot_sha256']})"
                        )

                auto_enc = json.dumps(item["auto"], ensure_ascii=False, allow_nan=False)
                teacher_canonical = json.dumps(
                    item["teacher"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                prior = conn.execute(
                    "SELECT teacher_evaluation, snapshot_sha256 FROM shadow_qa_audits WHERE task_id = ?",
                    (tid,),
                ).fetchone()
                if prior is not None and not force_overwrite:
                    try:
                        prior_canonical = json.dumps(
                            json.loads(prior["teacher_evaluation"]),
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                    except (TypeError, ValueError):
                        prior_canonical = ""
                    if prior_canonical == teacher_canonical and (
                        prior["snapshot_sha256"] in (None, expected_sha)
                    ):
                        # Idempotent retry of identical audit content.
                        conn.execute("UPDATE shadow_scoring_logs SET audited = 1 WHERE task_id = ?", (tid,))
                        continue
                    raise ValueError(
                        f"{tid}: conflicting QA audit already committed (pass force_overwrite=True to replace)"
                    )

                teacher_enc = json.dumps(item["teacher"], ensure_ascii=False, allow_nan=False)
                conn.execute(
                    """
                    INSERT INTO shadow_qa_audits (
                        task_id, protocol_id, video_path, snapshot_sha256, sampling_reason,
                        auto_snapshot, teacher_evaluation, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        protocol_id=excluded.protocol_id,
                        video_path=excluded.video_path,
                        snapshot_sha256=excluded.snapshot_sha256,
                        sampling_reason=excluded.sampling_reason,
                        auto_snapshot=excluded.auto_snapshot,
                        teacher_evaluation=excluded.teacher_evaluation,
                        source=excluded.source,
                        audited_at=CURRENT_TIMESTAMP
                    """,
                    (
                        tid,
                        pid,
                        str(vpath) if vpath else None,
                        str(expected_sha),
                        str(sampling_reason) if sampling_reason else None,
                        auto_enc,
                        teacher_enc,
                        str(source),
                    ),
                )
                conn.execute(
                    "UPDATE shadow_scoring_logs SET audited = 1 WHERE task_id = ?",
                    (tid,),
                )
        return len(audits)

    def export_committed_shadow_qa_pairs(self, *, protocol_id=None):
        """Re-export all committed internal QA audits as eval_teacher_agreement.py pairs."""
        clauses = []
        params = []
        if protocol_id:
            clauses.append("protocol_id = ?")
            params.append(str(protocol_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT task_id, protocol_id, video_path, snapshot_sha256, sampling_reason,
                   auto_snapshot, teacher_evaluation, source, audited_at
            FROM shadow_qa_audits
            {where}
            ORDER BY audited_at ASC, task_id ASC
        """
        with self._lock, self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        pairs = []
        for row in rows:
            try:
                auto_eval = json.loads(row["auto_snapshot"])
                teacher_eval = json.loads(row["teacher_evaluation"])
            except (TypeError, ValueError):
                continue
            pairs.append({
                "taskId": row["task_id"],
                "protocolId": row["protocol_id"],
                "videoPath": row["video_path"],
                "snapshotSha256": row["snapshot_sha256"],
                "samplingReason": row["sampling_reason"],
                "source": row["source"],
                "auditedAt": row["audited_at"],
                "auto": auto_eval,
                "teacher": teacher_eval,
            })
        return pairs

    def list_shadow_records(self, *, protocol_id=None, unaudited_only=False, limit=100):
        """Return shadow scoring records ordered by quality risk first, then recency."""
        clauses = []
        params = []
        if protocol_id:
            clauses.append("protocol_id = ?")
            params.append(str(protocol_id))
        if unaudited_only:
            clauses.append("audited = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT task_id, protocol_id, experiment_tier, video_path, model_id,
                   overall_score, max_score, quality_proxy_count, quality_attenuated,
                   quality_alert, min_quality_proxy_score, heuristic_step_count,
                   shadow_payload, audited, created_at
            FROM shadow_scoring_logs
            {where}
            ORDER BY quality_attenuated DESC, quality_alert DESC, created_at DESC
            LIMIT ?
        """
        params.append(max(1, int(limit)))
        with self._lock, self._connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        records = []
        for row in rows:
            try:
                payload = json.loads(row["shadow_payload"])
            except (TypeError, ValueError):
                payload = {}
            records.append({
                "taskId": row["task_id"],
                "protocolId": row["protocol_id"],
                "experimentTier": row["experiment_tier"],
                "videoPath": row["video_path"],
                "modelId": row["model_id"],
                "overallScore": row["overall_score"],
                "maxScore": row["max_score"],
                "qualityProxyCount": row["quality_proxy_count"],
                "qualityAttenuated": bool(row["quality_attenuated"]),
                "qualityAlert": bool(row["quality_alert"]),
                "minQualityProxyScore": row["min_quality_proxy_score"],
                "heuristicStepCount": row["heuristic_step_count"],
                "audited": bool(row["audited"]),
                "createdAt": row["created_at"],
                "payload": payload,
            })
        return records

    def summarize_shadow_scoring(self):
        """Aggregate shadow scoring counts & quality proxy alerts per experiment for internal QA."""
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT protocol_id,
                       MAX(experiment_tier) AS experiment_tier,
                       COUNT(*) AS total_count,
                       SUM(CASE WHEN audited = 1 THEN 1 ELSE 0 END) AS audited_count,
                       SUM(CASE WHEN quality_attenuated = 1 THEN 1 ELSE 0 END) AS attenuated_count,
                       SUM(CASE WHEN quality_alert = 1 THEN 1 ELSE 0 END) AS alert_count,
                       SUM(CASE WHEN quality_proxy_count > 0 THEN 1 ELSE 0 END) AS proxy_checked_count,
                       AVG(overall_score) AS avg_score,
                       MIN(min_quality_proxy_score) AS min_proxy_score,
                       MAX(created_at) AS latest_at
                FROM shadow_scoring_logs
                GROUP BY protocol_id
                ORDER BY total_count DESC, protocol_id ASC
                """
            ).fetchall()
            committed_audits = int(
                conn.execute("SELECT COUNT(*) AS c FROM shadow_qa_audits").fetchone()["c"] or 0
            )
        by_experiment = []
        total_records = 0
        audited_records = 0
        attenuated_records = 0
        alerted_records = 0
        for row in rows:
            t = int(row["total_count"] or 0)
            a = int(row["audited_count"] or 0)
            q = int(row["attenuated_count"] or 0)
            al = int(row["alert_count"] or 0)
            total_records += t
            audited_records += a
            attenuated_records += q
            alerted_records += al
            by_experiment.append({
                "protocolId": row["protocol_id"],
                "experimentTier": row["experiment_tier"],
                "totalRecords": t,
                "auditedRecords": a,
                "unauditedRecords": t - a,
                "attenuatedRecords": q,
                "alertedRecords": al,
                "proxyCheckedRecords": int(row["proxy_checked_count"] or 0),
                "avgOverallScore": round(float(row["avg_score"]), 2) if row["avg_score"] is not None else None,
                "minQualityProxyScore": round(float(row["min_proxy_score"]), 3) if row["min_proxy_score"] is not None else None,
                "latestAt": row["latest_at"],
            })
        return {
            "totalRecords": total_records,
            "auditedRecords": audited_records,
            "unauditedRecords": total_records - audited_records,
            "attenuatedRecords": attenuated_records,
            "alertedRecords": alerted_records,
            "committedAuditCount": committed_audits,
            "byExperiment": by_experiment,
        }

    def update(self, task_id, *, status=None, progress=None, message=None, result=_UNSET):
        """Throttle progress only; state, phase messages and results commit immediately."""
        with self._lock:
            now = self._clock()
            progress_only = status is None and result is _UNSET and progress is not None
            if progress_only and now - self._last_progress_write.get(task_id, float('-inf')) < self._interval:
                return
            if status is not None and status not in {"processing", *_TERMINAL}:
                raise ValueError(f"Invalid task status: {status}")
            with self._connection() as conn:
                # Cleanup takes the same SQLite writer lock before scanning files.
                # Acquire it before creating a sidecar, not only at UPDATE time.
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT status FROM analysis_tasks WHERE task_id = ?", (task_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(task_id)
                if row["status"] in _TERMINAL:
                    raise ValueError("Cannot update a terminal task")
                fields, values = [], []
                for key, value in (("status", status), ("progress", progress), ("message", message)):
                    if value is not None:
                        fields.append(f"{key} = ?")
                        values.append(value)
                if result is not _UNSET:
                    result_path = self._save_result(result) if result is not None else None
                    fields.append("result_path = ?")
                    values.append(result_path)
                if not fields:
                    return
                fields.append("updated_at = CURRENT_TIMESTAMP")
                conn.execute(
                    f"UPDATE analysis_tasks SET {', '.join(fields)} WHERE task_id = ?",
                    [*values, task_id],
                )
            if status in _TERMINAL:
                self._last_progress_write.pop(task_id, None)
            else:
                self._last_progress_write[task_id] = now

    def _save_result(self, result):
        name = f"{uuid.uuid4().hex}.json"
        temporary = self.result_dir / f"{name}.tmp"
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.result_dir / name)
        finally:
            temporary.unlink(missing_ok=True)
        return name
