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
                    "label": "weigh",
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
    automatic = store.get("t")["result"]
    assert automatic["experimentEvaluation"]["steps"][0]["evidence"]
    # 2s out of 6s target with confidence 0.8 earns graded partial score (8/15), not full marks.
    assert automatic["experimentEvaluation"]["steps"][0]["score"] == 8
    assert automatic["overallScore"] == automatic["experimentEvaluation"]["overallScore"]
    assert automatic["overallScore"] == round(8 / 90 * 100)
    observer.reset_mock()
    store.create("manual")
    module.run_protocol_analysis(
        store,
        "manual",
        "video",
        evaluation_module.build_protocol("custom-circuit", steps=["接线", "读数"]),
        observer=observer,
    )
    observer.assert_not_called()
    assert (
        store.get("manual")["result"]["experimentEvaluation"]["experimentName"]
        == "custom-circuit"
    )


def test_observer_only_allows_the_actions_of_the_selected_experiment(monkeypatch):
    module = importlib.import_module("experiment_inference")
    evaluation_module = importlib.import_module("experiment_evaluation")
    observer = module.observer_for(evaluation_module.build_protocol("titration"))
    assert observer.func is module.observe_universal_video
    assert observer.args[0] == [
        "drip_titrate", "handle_equipment", "pour_transfer", "read_instrument", "write_record",
    ]


def test_pendulum_observer_uses_the_round5_fusion_model_by_default(monkeypatch):
    module = importlib.import_module("experiment_inference")
    evaluation_module = importlib.import_module("experiment_evaluation")
    monkeypatch.delenv("LAB_PENDULUM_MODEL", raising=False)
    monkeypatch.delenv("LAB_PENDULUM_STEP_ALIGNMENT", raising=False)
    observer = module.observer_for(evaluation_module.build_protocol("mechanics"))
    assert observer.func is module.observe_universal_video
    assert observer.keywords == {"pendulum_model": "fusion", "step_alignment": False}


def test_pendulum_model_can_be_switched_back_by_environment(monkeypatch):
    module = importlib.import_module("experiment_inference")
    evaluation_module = importlib.import_module("experiment_evaluation")
    monkeypatch.setenv("LAB_PENDULUM_MODEL", "legacy")
    monkeypatch.delenv("LAB_PENDULUM_STEP_ALIGNMENT", raising=False)
    observer = module.observer_for(evaluation_module.build_protocol("mechanics"))
    assert observer.keywords == {"pendulum_model": "legacy", "step_alignment": False}


def test_unknown_pendulum_model_falls_back_to_the_default(monkeypatch, caplog):
    module = importlib.import_module("experiment_inference")
    evaluation_module = importlib.import_module("experiment_evaluation")
    monkeypatch.setenv("LAB_PENDULUM_MODEL", "round6")
    monkeypatch.delenv("LAB_PENDULUM_STEP_ALIGNMENT", raising=False)
    observer = module.observer_for(evaluation_module.build_protocol("mechanics"))
    assert observer.keywords == {"pendulum_model": "fusion", "step_alignment": False}
    assert "round6" in caplog.text


def test_other_experiments_do_not_get_a_pendulum_model(monkeypatch):
    module = importlib.import_module("experiment_inference")
    evaluation_module = importlib.import_module("experiment_evaluation")
    monkeypatch.setenv("LAB_PENDULUM_MODEL", "round5")
    observer = module.observer_for(evaluation_module.build_protocol("titration"))
    assert observer.keywords == {}


def test_pendulum_model_flag_reaches_the_inference_command(tmp_path, monkeypatch):
    module = importlib.import_module("experiment_inference")
    commands = []

    def run(command, log_path, timeout):
        commands.append((command, timeout))
        (tmp_path / "observations.json").write_text('{"observations": [], "modelInfo": {}}', encoding="utf-8")

    monkeypatch.setattr(module, "_run", run)
    module.observe_universal_video(["measure_length"], "video.mp4", tmp_path, lambda *_args: None, pendulum_model="fusion")
    command, timeout = commands[0]
    assert command[command.index("--pendulum-model") + 1] == "fusion"
    assert timeout == module.PENDULUM_FUSION_TIMEOUT_SECONDS > module.INFERENCE_TIMEOUT_SECONDS


def test_universal_observer_passes_the_allowed_actions_to_the_model(tmp_path, monkeypatch):
    module = importlib.import_module("experiment_inference")
    commands = []

    def run(command, log_path, timeout):
        commands.append(command)
        (tmp_path / "observations.json").write_text(
            '{"observations": [], "modelInfo": {"name": "通用动作识别模型"}}', encoding="utf-8"
        )

    monkeypatch.setattr(module, "_run", run)
    result = module.observe_universal_video(["heat", "weigh"], "video.mp4", tmp_path, lambda *_args: None)
    assert commands[0][commands[0].index("--allowed") + 1] == "heat,weigh"
    assert "--pendulum-model" not in commands[0]
    assert result["modelInfo"]["name"] == "通用动作识别模型"


def test_step_alignment_flag_forwarded_for_fusion_but_not_legacy(tmp_path, monkeypatch):
    module = importlib.import_module("experiment_inference")
    commands = []

    def run(command, log_path, timeout):
        commands.append(command)
        (tmp_path / "observations.json").write_text('{"observations": [], "modelInfo": {}}', encoding="utf-8")

    monkeypatch.setattr(module, "_run", run)
    module.observe_universal_video(
        ["measure_length"], "video.mp4", tmp_path, lambda *_args: None,
        pendulum_model="fusion", step_alignment=True,
    )
    module.observe_universal_video(
        ["measure_length"], "video.mp4", tmp_path, lambda *_args: None,
        pendulum_model="legacy", step_alignment=True,
    )
    assert "--step-alignment" in commands[0]
    assert "--step-alignment" not in commands[1]


def test_teacher_review_endpoint_handles_legacy_payload_without_order_penalty(tmp_path, monkeypatch):
    client, store, _, _ = server(tmp_path, monkeypatch)
    evaluation_module = importlib.import_module("experiment_evaluation")
    legacy_eval = evaluation_module.evaluate_experiment(
        evaluation_module.build_protocol("alum_preparation"), []
    )
    legacy_eval.pop("orderPenalty", None)
    store.create("legacy-task")
    store.update(
        "legacy-task",
        status="completed",
        progress=100,
        result={"experimentEvaluation": legacy_eval},
    )
    rows = [
        {"stepId": step["id"], "score": step["maxScore"], "comment": "旧版复核"}
        for step in legacy_eval["steps"]
    ]
    response = client.post(
        "/api/analyze/experiment/legacy-task/review",
        json={"revision": 0, "steps": rows},
    )
    assert response.status_code == 200
    assert response.json["evaluation"]["overallScore"] == 100
    assert response.json["revision"] == 1

def test_restoring_old_fallback_replaces_the_reference_only_in_the_response(tmp_path, monkeypatch):
    client, store, _, _ = server(tmp_path, monkeypatch)
    old = {
        "protocolId": "electricity", "modelInfo": {"specialistModelId": "universal"},
        "accuracyNote": "旧专项成绩 79.77%", "overallScore": 37, "steps": [],
    }
    store.create("old")
    store.update("old", status="completed", result={"experimentEvaluation": old})
    result = client.get("/api/analyze/experiment/old").json["result"]["experimentEvaluation"]
    assert "通用动作模型" in result["accuracyNote"] and "%" not in result["accuracyNote"]
    assert result["overallScore"] == 37
    assert store.get("old")["result"]["experimentEvaluation"] == old
