import concurrent.futures
import os
import sqlite3
import threading
import time
import uuid

import pytest

from analysis_tasks import AnalysisTaskStore


def seed(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    for task_id in ("old", "active", "reviewed", "recent", "failed"):
        store.create(task_id)
    for task_id in ("old", "reviewed", "recent"):
        store.update(task_id, status="completed", result={"id": task_id})
    store.update("active", status="processing", result={"keep": True})
    store.update("failed", status="error")
    store.save_review("reviewed", {"keep": True}, expected_revision=0)
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE analysis_tasks SET updated_at='2000-01-01 00:00:00' WHERE task_id != 'recent'")
    old_time = time.time() - 40 * 86400
    for path in store.result_dir.iterdir():
        os.utime(path, (old_time, old_time))
    extras = {}
    for label, suffix, old in (("orphan", ".json", True), ("tmp", ".json.tmp", True),
                               ("fresh", ".json", False), ("writing", ".json.tmp", False)):
        path = store.result_dir / f"{uuid.uuid4().hex}{suffix}"
        path.write_text("{}", encoding="utf-8")
        if old:
            os.utime(path, (old_time, old_time))
        extras[label] = path
    (store.result_dir / "notes.json").write_text("keep", encoding="utf-8")
    return store, extras


def test_cleanup_defaults_to_preview_and_apply_preserves_live_and_reviewed_tasks(tmp_path):
    from cleanup_analysis_tasks import cleanup_tasks
    store, extra = seed(tmp_path)
    before = sorted(p.name for p in store.result_dir.iterdir())
    plan = cleanup_tasks(store.db_path)
    assert plan["mode"] == "dry-run"
    assert set(plan["tasks"]) == {"old", "failed"}
    assert sorted(p.name for p in store.result_dir.iterdir()) == before
    assert store.get("old") is not None
    applied = cleanup_tasks(store.db_path, apply=True)
    assert applied["mode"] == "apply"
    assert store.get("old") is None
    assert store.get("failed") is None
    for task_id in ("active", "reviewed", "recent"):
        assert store.get(task_id)["result"] is not None
    assert not extra["orphan"].exists()
    assert not extra["tmp"].exists()
    assert extra["fresh"].exists()
    assert extra["writing"].exists()
    assert (store.result_dir / "notes.json").exists()
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT revision FROM analysis_task_reviews WHERE task_id='reviewed'").fetchone() == (1,)


@pytest.mark.parametrize("days", [0, -1, float("nan"), float("inf")])
def test_cleanup_rejects_invalid_retention(tmp_path, days):
    from cleanup_analysis_tasks import cleanup_tasks
    store, _ = seed(tmp_path)
    with pytest.raises(ValueError):
        cleanup_tasks(store.db_path, days=days, apply=True)
    assert store.get("old") is not None


def test_cleanup_does_not_create_a_missing_database(tmp_path):
    from cleanup_analysis_tasks import cleanup_tasks
    db = tmp_path / "missing.sqlite3"
    with pytest.raises(FileNotFoundError):
        cleanup_tasks(db)
    assert not db.exists()


def test_cleanup_rejects_escape_paths_before_any_deletions(tmp_path):
    from cleanup_analysis_tasks import cleanup_tasks
    store, extra = seed(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE analysis_tasks SET result_path='../outside.json' WHERE task_id='old'")
    with pytest.raises(ValueError):
        cleanup_tasks(store.db_path, apply=True)
    assert outside.read_text(encoding="utf-8") == "keep"
    assert extra["orphan"].exists()


def test_cleanup_waits_for_result_publication_before_deciding_orphans(tmp_path, monkeypatch):
    from cleanup_analysis_tasks import cleanup_tasks
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    store.create("live")
    written, release, scanning = threading.Event(), threading.Event(), threading.Event()
    original = store._save_result

    def pause_result(result):
        name = original(result)
        old = time.time() - 40 * 86400
        os.utime(store.result_dir / name, (old, old))
        written.set()
        assert release.wait(5)
        return name

    def cleanup():
        scanning.set()
        return cleanup_tasks(store.db_path, apply=True)

    monkeypatch.setattr(store, "_save_result", pause_result)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        worker = pool.submit(store.update, "live", status="completed", result={"keep": True})
        assert written.wait(5)
        cleaner = pool.submit(cleanup)
        try:
            assert scanning.wait(5)
            with pytest.raises(concurrent.futures.TimeoutError):
                cleaner.result(timeout=0.15)
        finally:
            release.set()
        worker.result(timeout=5)
        assert cleaner.result(timeout=5)["files"] == []
    assert store.get("live")["result"] == {"keep": True}


def test_cli_default_and_apply_switch(tmp_path):
    import json
    import subprocess
    import sys
    from cleanup_analysis_tasks import __file__ as script
    store, _ = seed(tmp_path)
    command = [sys.executable, script, "--db", str(store.db_path), "--days", "30"]
    preview = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
    assert json.loads(preview.stdout)["mode"] == "dry-run"
    assert store.get("old") is not None
    subprocess.run([*command, "--apply"], check=True, capture_output=True)
    assert store.get("old") is None
