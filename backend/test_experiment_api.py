import importlib
from pathlib import Path
from unittest.mock import Mock

from flask import Flask

from analysis_tasks import AnalysisTaskStore


class InlineThread:
    def __init__(self, target, args, **_kwargs):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


def server(tmp_path, monkeypatch):
    module = importlib.import_module("experiment_api")
    monkeypatch.setattr(module.threading, "Thread", InlineThread)
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    runner = Mock(
        side_effect=lambda task_id, path, protocol: store.update(
            task_id,
            status="completed",
            progress=100,
            result={
                "experimentEvaluation": importlib.import_module(
                    "experiment_evaluation"
                ).evaluate_experiment(protocol, [])
            },
        )
    )
    app = Flask(__name__)
    app.register_blueprint(
        module.create_experiment_blueprint(store, tmp_path, runner=runner)
    )
    video = tmp_path / "video.mp4"
    video.touch()
    return app.test_client(), store, runner, video


def test_submission_uses_selected_experiment_not_steps_guessed_from_motion(
    tmp_path, monkeypatch
):
    client, store, runner, video = server(tmp_path, monkeypatch)
    submitted = client.post(
        "/api/analyze/experiment",
        json={"videoPath": str(video), "typeId": "hydra_acid"},
    )
    assert submitted.status_code == 200
    task_id = submitted.json["taskId"]
    assert runner.call_args.args[2]["id"] == "hydra_acid"
    assert store.get(task_id)["videoPath"] == str(video.resolve())
    result = client.get(f"/api/analyze/experiment/{task_id}")
    assert (
        result.json["result"]["experimentEvaluation"]["experimentName"]
        == "探究酸对水螅的影响"
    )


def test_endpoint_persists_partial_and_complete_reviews_and_rejects_stale_edit(
    tmp_path, monkeypatch
):
    client, store, _, video = server(tmp_path, monkeypatch)
    task_id = client.post(
        "/api/analyze/experiment",
        json={"videoPath": str(video), "typeId": "planaria_cutting"},
    ).json["taskId"]
    evaluation = store.get(task_id)["result"]["experimentEvaluation"]
    rows = [
        {"stepId": step["id"], "score": 0, "comment": "教师复核"}
        for step in evaluation["steps"]
    ]
    url = f"/api/analyze/experiment/{task_id}/review"
    response = client.post(url, json={"revision": 0, "steps": rows})
    assert response.status_code == 200
    assert response.json["evaluation"]["overallScore"] == 0
    assert response.json["revision"] == 1
    assert client.post(url, json={"revision": 0, "steps": rows}).status_code == 409
    restarted = AnalysisTaskStore(store.db_path)
    assert restarted.get(task_id)["result"]["experimentEvaluation"]["overallScore"] == 0
    assert (
        client.post(
            url, json={"revision": 1, "steps": [{"stepId": "cut", "score": 900}]}
        ).status_code
        == 400
    )


def test_endpoint_rejects_bad_requests_and_files_outside_upload_root(
    tmp_path, monkeypatch
):
    client, _, runner, video = server(tmp_path, monkeypatch)
    assert client.post("/api/analyze/experiment", json={}).status_code == 400
    assert client.post("/api/analyze/experiment", json=[]).status_code == 400
    assert (
        client.post(
            "/api/analyze/experiment",
            json={"videoPath": str(video), "typeId": "unconfigured"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/analyze/experiment",
            json={"videoPath": str(Path(__file__)), "typeId": "hydra_acid"},
        ).status_code
        == 400
    )
    assert client.get("/api/analyze/experiment/missing").status_code == 404
    assert (
        client.post(
            "/api/analyze/experiment/missing/review", json={"revision": 0, "steps": []}
        ).status_code
        == 404
    )
    runner.assert_not_called()


def test_task_keeps_scoring_available_when_recognition_fails(tmp_path):
    module = importlib.import_module("experiment_api")
    evaluation_module = importlib.import_module("experiment_evaluation")
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    store.create("t")
    module.run_protocol_analysis(
        store,
        "t",
        str(tmp_path / "video.mp4"),
        evaluation_module.build_protocol("alum_preparation"),
        observer=Mock(side_effect=RuntimeError("模型不可用")),
    )
    task = store.get("t")
    assert task["status"] == "completed"
    evaluation = task["result"]["experimentEvaluation"]
    assert evaluation["overallScore"] is None
    assert "模型不可用" in evaluation["modelInfo"]["error"]
    assert all(step["score"] is None for step in evaluation["steps"])


def test_supported_task_binds_observations_and_other_experiments_skip_candidate(
    tmp_path,
):
    module = importlib.import_module("experiment_api")
    evaluation_module = importlib.import_module("experiment_evaluation")
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    observer = Mock(
        return_value={
            "observations": [
                {
                    "id": "o",
                    "label": "weighing",
                    "start": 0,
                    "end": 2,
                    "confidence": 0.8,
                }
            ],
            "modelInfo": {"name": "候选"},
        }
    )
    store.create("t")
    module.run_protocol_analysis(
        store,
        "t",
        "video",
        evaluation_module.build_protocol("alum_preparation"),
        observer=observer,
    )
    assert store.get("t")["result"]["experimentEvaluation"]["steps"][0]["evidence"]
    observer.reset_mock()
    store.create("manual")
    module.run_protocol_analysis(
        store,
        "manual",
        "video",
        evaluation_module.build_protocol("electricity", steps=["接线", "读数"]),
        observer=observer,
    )
    observer.assert_not_called()
    assert (
        store.get("manual")["result"]["experimentEvaluation"]["experimentName"]
        == "electricity"
    )
