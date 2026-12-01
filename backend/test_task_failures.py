import sqlite3

import pytest

from experiment_api import create_experiment_blueprint, run_protocol_analysis
from test_analysis_task_persistence import boot_server


@pytest.mark.parametrize("damage", ["missing", "invalid-json", "invalid-encoding"])
def test_result_damage_returns_json_error_on_both_status_routes(tmp_path, damage):
    client, server = boot_server(tmp_path)
    store = server["task_store"]
    client.application.register_blueprint(create_experiment_blueprint(store, tmp_path))
    store.create("done")
    store.update("done", status="completed", result={"overallScore": 0})
    result_file = next(store.result_dir.glob("*.json"))
    if damage == "missing":
        result_file.unlink()
    else:
        result_file.write_bytes(b"broken json" if damage == "invalid-json" else b"\xff")
    for url in ("/api/analyze/async/done", "/api/analyze/experiment/done"):
        response = client.get(url)
        assert response.is_json, "damaged result must not produce Flask HTML error pages"
        assert response.json["status"] == "error"
        assert response.json["message"] == "结果文件丢失或损坏"


def test_worker_error_write_failure_has_queryable_fallback(tmp_path, monkeypatch, caplog):
    client, server = boot_server(tmp_path)
    store = server["task_store"]
    store.create("disk-full")
    original_update = store.update
    failures = []

    def fail_error_write(task_id, **fields):
        if fields.get("status") == "error":
            failures.append(task_id)
            raise sqlite3.OperationalError("database or disk is full")
        return original_update(task_id, **fields)

    monkeypatch.setattr(store, "update", fail_error_write)
    # Missing inferenceSupported triggers a real worker failure after processing.
    try:
        run_protocol_analysis(store, "disk-full", "fixture.mp4", {"name": "fixture"})
    except sqlite3.OperationalError:
        pass  # The pre-fix implementation lets the secondary write failure escape.
    response = client.get("/api/analyze/async/disk-full")
    assert response.json["status"] == "error", "failed worker must not remain processing"
    assert len(failures) == 3
    assert "重试" in response.json["message"]
    assert "database or disk is full" in caplog.text
    # The fallback must work even when subsequent database reads also fail.
    def no_connection():
        raise sqlite3.OperationalError("database unreadable")
    monkeypatch.setattr(store, "_connection", no_connection)
    assert client.get("/api/analyze/async/disk-full").json["status"] == "error"


def test_transient_error_write_is_retried_and_survives_restart(tmp_path, monkeypatch):
    client, server = boot_server(tmp_path)
    store = server["task_store"]
    store.create("retry")
    original_update = store.update
    attempts = []

    def fail_once(task_id, **fields):
        if fields.get("status") == "error":
            attempts.append(task_id)
            if len(attempts) == 1:
                raise OSError("temporary I/O failure")
        return original_update(task_id, **fields)

    monkeypatch.setattr(store, "update", fail_once)
    run_protocol_analysis(store, "retry", "fixture.mp4", {"name": "fixture"})
    assert len(attempts) == 2
    restarted, _ = boot_server(tmp_path)
    assert restarted.get("/api/analyze/async/retry").json["status"] == "error"


def test_late_worker_failure_does_not_replace_completed_result(tmp_path):
    _, server = boot_server(tmp_path)
    store = server["task_store"]
    store.create("done")
    store.update("done", status="completed", result={"keep": True})
    with pytest.raises(ValueError, match="terminal"):
        store.record_failure("done", "late failure")
    assert store.get("done")["status"] == "completed"
    assert store.get("done")["result"] == {"keep": True}


def test_unknown_worker_task_does_not_leave_a_phantom_error(tmp_path):
    client, server = boot_server(tmp_path)
    store = server["task_store"]
    with pytest.raises(KeyError):
        store.record_failure("missing", "late failure")
    assert store.get("missing") is None
    assert client.get("/api/analyze/async/missing").status_code == 404
