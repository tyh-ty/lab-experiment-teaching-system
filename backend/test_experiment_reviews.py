"""Reviews survive restart while original inference results stay immutable."""

import json

import pytest

from analysis_tasks import AnalysisTaskStore


def test_review_survives_restart_without_rewriting_original_result(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    original = {"overallScore": None, "experimentEvaluation": {"overallScore": None}}
    store.create("task")
    store.update("task", status="completed", result=original)
    result_file = next(store.result_dir.glob("*.json"))
    before = result_file.read_bytes()
    revision = store.save_review("task", {"overallScore": 0}, expected_revision=0)
    assert revision == 1
    restarted = AnalysisTaskStore(store.db_path)
    assert restarted.get("task")["result"]["experimentEvaluation"]["overallScore"] == 0
    assert restarted.get("task")["result"]["reviewRevision"] == 1
    assert result_file.read_bytes() == before
    assert json.loads(before) == original


def test_stale_review_and_non_completed_task_are_rejected(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    store.create("pending")
    with pytest.raises(ValueError):
        store.save_review("pending", {}, expected_revision=0)
    with pytest.raises(KeyError):
        store.save_review("unknown", {}, expected_revision=0)
    store.update("pending", status="completed", result={"experimentEvaluation": {}})
    store.save_review("pending", {}, expected_revision=0)
    with pytest.raises(ValueError, match="revision"):
        store.save_review("pending", {}, expected_revision=0)
