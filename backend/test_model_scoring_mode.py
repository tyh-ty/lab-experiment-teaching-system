"""The page must receive model scores without a teacher approval gate."""

from unittest.mock import Mock

from analysis_tasks import AnalysisTaskStore
from experiment_api import run_protocol_analysis
from experiment_evaluation import build_protocol


def test_pendulum_worker_persists_automatic_scores_without_teacher_review(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    store.create("model-score")
    segments = [("measure_length", 0, 6), ("measure_diameter", 8, 14), ("measure_length", 16, 22),
                ("release_timing", 24, 26), ("observe_timing", 26, 90), ("write_record", 92, 96)]
    observer = Mock(return_value={
        "observations": [
            {"id": str(i), "label": label, "start": start, "end": end, "confidence": 0.95}
            for i, (label, start, end) in enumerate(segments)
        ],
        "modelInfo": {"name": "单摆动作识别模型"},
    })
    run_protocol_analysis(store, "model-score", "video.mp4", build_protocol("mechanics"), observer=observer)
    task = store.get("model-score")
    result = task["result"]
    assert observer.call_count == 1
    assert task["status"] == "completed"
    assert result["overallScore"] == 100
    assert result["experimentEvaluation"]["scoringMode"] == "automatic"
    assert result["experimentEvaluation"]["requiresReview"] is False
    assert all(row["status"] == "auto_scored" for row in result["steps"])
    assert AnalysisTaskStore(store.db_path).get("model-score")["result"]["overallScore"] == 100


def test_failed_model_does_not_claim_automatic_scoring_completed(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    store.create("failed-model")
    run_protocol_analysis(
        store, "failed-model", "video.mp4", build_protocol("mechanics"),
        observer=Mock(side_effect=RuntimeError("模型不可用")),
    )
    task = store.get("failed-model")
    assert task["result"]["overallScore"] is None
    assert task["message"] != "自动打分完成"
    assert "无法" in task["message"]
