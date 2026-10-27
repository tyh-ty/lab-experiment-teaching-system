"""Durable task metadata and JSON results for the single Flask server process.

Construct once per server; call interrupt_incomplete once at startup. Each
operation owns its SQLite connection. Results stay in sidecar files so large
payloads do not inflate the metadata database. Back up this whole directory.
"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid


_UNSET = object()
_TERMINAL = {"completed", "error", "interrupted"}


class AnalysisTaskStore:
    def __init__(self, db_path, *, progress_interval=1.0, clock=time.monotonic):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.result_dir = self.db_path.parent / "task-results"
        self.result_dir.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._last_progress_write = {}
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
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_task_reviews (
                    task_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    evaluation TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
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

    def create(self, task_id, *, message="", video_path=None):
        with self._lock, self._connection() as conn:
            conn.execute("""
                INSERT INTO analysis_tasks (task_id, status, progress, message, video_path)
                VALUES (?, 'pending', 0, ?, ?)
            """, (task_id, message, video_path))

    def get(self, task_id):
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
