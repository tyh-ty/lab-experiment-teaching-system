"""
异步分析任务存储 —— SQLite 持久化

后端重启后：已完成任务的结果仍可查询；重启前未完成的任务标记为 error，
前端会收到明确的“任务中断”提示，而不是 404。
"""

import json
from contextlib import contextmanager
import sqlite3
import threading
import time
from pathlib import Path

INTERRUPTED_MESSAGE = "后端服务已重启，任务中断，请重新提交分析"
DEFAULT_RETENTION_DAYS = 7
SECONDS_PER_DAY = 86400

_FIELDS = ("status", "progress", "message", "result", "video_path")


def _json_default(obj):
    """兼容 numpy 标量/数组等非原生 JSON 类型"""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class TaskStore:
    def __init__(self, db_path, retention_days=DEFAULT_RETENTION_DAYS):
        self._db_path = str(Path(db_path))
        self._lock = threading.Lock()
        self._init_schema()
        self._recover(retention_days)

    @contextmanager
    def _connect(self):
        """加锁 + 自动提交/回滚 + 关闭连接"""
        with self._lock:
            conn = sqlite3.connect(self._db_path, timeout=10)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analysis_tasks (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    progress INTEGER DEFAULT 0,
                    message TEXT DEFAULT '',
                    result TEXT,
                    video_path TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)

    def _recover(self, retention_days):
        """启动时：清理过期任务，并把上次未完成的任务标记为中断"""
        now = time.time()
        with self._connect() as conn:
            conn.execute("DELETE FROM analysis_tasks WHERE updated_at < ?",
                         (now - retention_days * SECONDS_PER_DAY,))
            conn.execute(
                "UPDATE analysis_tasks SET status='error', message=?, updated_at=? "
                "WHERE status IN ('pending', 'processing')",
                (INTERRUPTED_MESSAGE, now))

    def create(self, task_id, message="任务已提交，等待处理...", video_path=None):
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO analysis_tasks (id, status, progress, message, video_path, created_at, updated_at) "
                "VALUES (?, 'pending', 0, ?, ?, ?, ?)",
                (task_id, message, video_path, now, now))

    def update(self, task_id, **fields):
        unknown = set(fields) - set(_FIELDS)
        if unknown:
            raise ValueError(f"Unknown task fields: {sorted(unknown)}")
        if not fields:
            return
        values = {k: (json.dumps(v, ensure_ascii=False, default=_json_default) if k == "result" else v)
                  for k, v in fields.items()}
        assignments = ", ".join(f"{k} = ?" for k in values)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE analysis_tasks SET {assignments}, updated_at = ? WHERE id = ?",
                (*values.values(), time.time(), task_id))

    def get(self, task_id):
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM analysis_tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        return {
            "status": row["status"],
            "progress": row["progress"],
            "message": row["message"] or "",
            "result": json.loads(row["result"]) if row["result"] else None,
            "videoPath": row["video_path"],
        }
