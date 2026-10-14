"""TaskStore 持久化测试  运行: python -m unittest test_task_store -v"""

import shutil
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from task_store import INTERRUPTED_MESSAGE, SECONDS_PER_DAY, TaskStore


class TaskStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.tmp_dir) / "tasks.db"

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_create_then_get_returns_pending_task(self):
        store = TaskStore(self.db_path)
        store.create("t1", message="已提交", video_path="/v.mp4")

        task = store.get("t1")

        self.assertEqual(task["status"], "pending")
        self.assertEqual(task["progress"], 0)
        self.assertEqual(task["message"], "已提交")
        self.assertIsNone(task["result"])
        self.assertEqual(task["videoPath"], "/v.mp4")

    def test_get_unknown_task_returns_none(self):
        self.assertIsNone(TaskStore(self.db_path).get("missing"))

    def test_update_round_trips_result_with_numpy_values(self):
        store = TaskStore(self.db_path)
        store.create("t1")
        result = {"score": np.float32(87.5), "frames": np.array([1, 2]), "label": "单摆"}

        store.update("t1", status="completed", progress=100, result=result)

        task = store.get("t1")
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["progress"], 100)
        self.assertEqual(task["result"], {"score": 87.5, "frames": [1, 2], "label": "单摆"})

    def test_update_rejects_unknown_fields(self):
        store = TaskStore(self.db_path)
        store.create("t1")
        with self.assertRaises(ValueError):
            store.update("t1", status="completed", bogus=1)

    def test_completed_task_survives_restart(self):
        store = TaskStore(self.db_path)
        store.create("t1")
        store.update("t1", status="completed", progress=100, result={"ok": True})

        restarted = TaskStore(self.db_path)

        task = restarted.get("t1")
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["result"], {"ok": True})

    def test_unfinished_tasks_marked_interrupted_on_restart(self):
        store = TaskStore(self.db_path)
        store.create("pending")
        store.create("running")
        store.update("running", status="processing", progress=40)

        restarted = TaskStore(self.db_path)

        for task_id in ("pending", "running"):
            task = restarted.get(task_id)
            self.assertEqual(task["status"], "error")
            self.assertEqual(task["message"], INTERRUPTED_MESSAGE)

    def test_expired_tasks_purged_on_restart(self):
        store = TaskStore(self.db_path)
        store.create("old")
        store.create("fresh")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE analysis_tasks SET updated_at = ? WHERE id = 'old'",
                         (time.time() - 8 * SECONDS_PER_DAY,))
        conn.close()

        restarted = TaskStore(self.db_path, retention_days=7)

        self.assertIsNone(restarted.get("old"))
        self.assertIsNotNone(restarted.get("fresh"))

    def test_concurrent_updates_do_not_fail(self):
        store = TaskStore(self.db_path)
        ids = [f"t{i}" for i in range(8)]
        for task_id in ids:
            store.create(task_id)
        errors = []

        def worker(task_id):
            try:
                for p in range(0, 101, 10):
                    store.update(task_id, progress=p)
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in ids]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertTrue(all(store.get(i)["progress"] == 100 for i in ids))


if __name__ == "__main__":
    unittest.main()
