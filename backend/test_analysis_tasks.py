import concurrent.futures
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from analysis_tasks import AnalysisTaskStore


def test_restart_preserves_terminal_results_and_interrupts_only_active_tasks(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    store = AnalysisTaskStore(path)
    for task_id in ("pending", "processing", "done", "failed"):
        store.create(task_id)
    store.update("processing", status="processing", progress=42)
    store.update("done", status="completed", progress=100, result={"overallScore": 0})
    store.update("failed", status="error", message="invalid video")
    restarted = AnalysisTaskStore(path)
    restarted.interrupt_incomplete()
    for task_id, progress in (("pending", 0), ("processing", 42)):
        task = restarted.get(task_id)
        assert task["status"] == "interrupted"
        assert task["progress"] == progress
        assert task["result"] is None
        assert "重试" in task["message"]
    assert restarted.get("done") == store.get("done")
    assert restarted.get("failed")["message"] == "invalid video"
    restarted.interrupt_incomplete()
    assert restarted.get("done")["result"] == {"overallScore": 0}


def test_result_is_readable_in_a_fresh_python_process(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    store = AnalysisTaskStore(path)
    store.create("done")
    store.update("done", status="completed", progress=100, result={"overallScore": 0})
    script = (
        "import json,sys; from analysis_tasks import AnalysisTaskStore; "
        "store=AnalysisTaskStore(sys.argv[1]); store.interrupt_incomplete(); "
        "print(json.dumps(store.get('done')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        cwd=str(Path(__file__).parent), check=True, capture_output=True, text=True,
    )
    task = json.loads(result.stdout)
    assert task["status"] == "completed"
    assert task["result"]["overallScore"] == 0


def test_progress_is_throttled_but_phases_and_completion_are_durable(tmp_path):
    now = [0.0]
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3", clock=lambda: now[0])
    store.create("t")
    store.update("t", status="processing")
    store.update("t", progress=5, message="skipped")
    assert store.get("t")["progress"] == 0
    now[0] = 1.0
    store.update("t", progress=20, message="persisted")
    assert store.get("t")["progress"] == 20
    store.update("t", progress=30)
    assert store.get("t")["progress"] == 20
    store.update("t", message="emotion stage")
    assert store.get("t")["message"] == "emotion stage"
    store.update("t", status="completed", progress=100, result={"done": True})
    assert store.get("t")["progress"] == 100


def test_multiple_worker_threads_use_independent_connections(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")

    def worker(index):
        task_id = str(index)
        store.create(task_id, video_path=f"video-{index}.mp4")
        store.update(task_id, status="processing")
        store.update(task_id, status="completed", progress=100, result={"index": index})
        return store.get(task_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(24)))
    assert [task["result"]["index"] for task in results] == list(range(24))
    assert all(task["status"] == "completed" for task in results)


def test_wal_and_sidecar_results_do_not_modify_custom_experiments(tmp_path):
    path = tmp_path / "tasks.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE custom_experiments (name TEXT)")
        conn.execute("INSERT INTO custom_experiments VALUES ('keep me')")
    store = AnalysisTaskStore(path)
    store.create("large")
    payload = {"keyframes": [{"image": "data:image/png;base64," + "a" * 200000}]}
    store.update("large", status="completed", result=payload)
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("SELECT name FROM custom_experiments").fetchall() == [("keep me",)]
        reference = conn.execute("SELECT result_path FROM analysis_tasks").fetchone()[0]
        assert len(reference) < 100
    assert (store.result_dir / reference).is_file()
    assert store.get("large")["result"] == payload
    assert not list(store.result_dir.glob("*.tmp"))


def test_failed_result_write_is_visible_and_does_not_complete_task(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    store.create("bad")
    with pytest.raises(TypeError):
        store.update("bad", status="completed", result={"bad": object()})
    assert store.get("bad")["status"] == "pending"
    assert store.get("bad")["result"] is None
    assert not list(store.result_dir.iterdir())
    store.update("bad", status="error", message="serialization failed")
    assert store.get("bad")["status"] == "error"


def test_invalid_updates_and_missing_results_are_not_silently_ignored(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    assert store.get("missing") is None
    with pytest.raises(KeyError):
        store.update("missing", status="error")
    store.create("t")
    with pytest.raises(ValueError, match="Invalid task status"):
        store.update("t", status="unknown")
    store.update("t")
    store.update("t", result=None)
    store.update("t", status="completed", result={"ok": True})
    with pytest.raises(ValueError, match="terminal"):
        store.update("t", status="processing")
    for result_file in store.result_dir.iterdir():
        result_file.unlink()
    with pytest.raises(FileNotFoundError):
        store.get("t")
