"""Task endpoint integration tests through normal imports; no model initialization."""

from unittest.mock import Mock

from flask import Flask

from task_api import create_task_store, create_task_blueprint
from experiment_api import run_protocol_analysis


def boot_server(directory):
    store = create_task_store(directory)
    thread_factory = Mock()
    app = Flask(__name__)
    app.register_blueprint(create_task_blueprint(
        store, directory / "output", analysis_runner=Mock(),
        semantic_runner=Mock(), generic_runner=Mock(), map_steps=Mock(),
        thread_factory=thread_factory,
    ))
    return app.test_client(), {"task_store": store, "thread_factory": thread_factory}


def test_completed_result_survives_server_restart(tmp_path):
    client, server = boot_server(tmp_path)
    video = tmp_path / "fixture.mp4"
    video.touch()
    submitted = client.post("/api/analyze/async", json={"videoPath": str(video)})
    assert submitted.status_code == 200
    task_id = submitted.json["taskId"]
    result = {"overallScore": 0, "keyframes": [{"time": 0, "label": "准备"}]}
    server["task_store"].update(task_id, status="completed", progress=100,
                                message="完成", result=result)
    expected = client.get(f"/api/analyze/async/{task_id}").json
    restarted, _ = boot_server(tmp_path)
    response = restarted.get(f"/api/analyze/async/{task_id}")
    assert response.status_code == 200
    assert response.json == expected


def test_restart_interrupts_pending_tasks_without_starting_workers(tmp_path):
    client, _ = boot_server(tmp_path)
    video = tmp_path / "fixture.mp4"
    video.touch()
    task_id = client.post("/api/analyze/semantic-keyframes", json={
        "videoPath": str(video), "experiment": "spring",
    }).json["taskId"]
    restarted, server = boot_server(tmp_path)
    response = restarted.get(f"/api/analyze/async/{task_id}")
    assert response.status_code == 200
    assert response.json["status"] == "interrupted"
    assert "重试" in response.json["message"]
    server["thread_factory"].assert_not_called()


def test_unknown_task_still_returns_404(tmp_path):
    client, _ = boot_server(tmp_path)
    assert client.get("/api/analyze/async/unknown").status_code == 404


def test_importable_real_worker_persists_success_and_error(tmp_path):
    client, server = boot_server(tmp_path)
    store = server["task_store"]
    # This deliberately incomplete protocol must produce a durable worker error.
    store.create("bad")
    run_protocol_analysis(store, "bad", "fixture.mp4", {"name": "fixture"})
    restarted, _ = boot_server(tmp_path)
    assert restarted.get("/api/analyze/async/bad").json["status"] == "error"
    # The normal protocol success path is covered in test_experiment_api.py;
    # build a real preset here too, without starting any model inference.
    from experiment_evaluation import build_protocol
    store.create("preset")
    run_protocol_analysis(store, "preset", "fixture.mp4", build_protocol("hydra_acid"),
                          observer=lambda *_: {"observations": []})
    assert client.get("/api/analyze/async/preset").json["status"] == "completed"


def test_task_endpoints_reject_out_of_bounds_and_non_video_paths(tmp_path):
    upload_root = tmp_path / "uploads"
    upload_root.mkdir()
    outside_video = tmp_path / "outside.mp4"
    outside_video.touch()
    non_video = upload_root / "notes.txt"
    non_video.write_text("not a video", encoding="utf-8")

    store = create_task_store(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(create_task_blueprint(
        store, tmp_path / "output", analysis_runner=Mock(),
        semantic_runner=Mock(), generic_runner=Mock(), map_steps=Mock(),
        thread_factory=Mock(), upload_root=upload_root,
    ))
    client = app.test_client()

    traversal = str(upload_root / ".." / "outside.mp4")
    for endpoint in ("/api/analyze/async", "/api/analyze/semantic-keyframes"):
        assert client.post(endpoint, json={"videoPath": str(outside_video)}).status_code == 400
        assert client.post(endpoint, json={"videoPath": traversal}).status_code == 400
        assert client.post(endpoint, json={"videoPath": str(non_video)}).status_code == 400
        assert client.post(endpoint, json=["not-a-dict"]).status_code == 400


def test_invalid_step_and_bad_multipart_leave_no_temp_files(tmp_path):
    import io

    output_dir = tmp_path / "output"
    store = create_task_store(tmp_path)
    app = Flask(__name__)
    app.register_blueprint(create_task_blueprint(
        store, output_dir, analysis_runner=Mock(),
        semantic_runner=Mock(), generic_runner=Mock(), map_steps=Mock(),
        thread_factory=Mock(), upload_root=tmp_path,
    ))
    client = app.test_client()

    for bad_step in ("0", "-3", "abc"):
        resp = client.post(
            f"/api/analyze/async?step={bad_step}",
            data={"video": (io.BytesIO(b"fake"), "clip.mp4")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 400
        resp2 = client.post(
            f"/api/analyze/semantic-keyframes?step={bad_step}",
            data={"video": (io.BytesIO(b"fake"), "clip.mp4")},
            content_type="multipart/form-data",
        )
        assert resp2.status_code == 400

    bad_ext = client.post(
        "/api/analyze/async",
        data={"video": (io.BytesIO(b"fake"), "malware.exe")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    assert not list(output_dir.glob("upload_*"))


def test_multipart_temp_file_is_cleaned_up_even_when_worker_fails(tmp_path):
    import io

    output_dir = tmp_path / "output"
    store = create_task_store(tmp_path)
    seen_paths = []

    class InlineThread:
        def __init__(self, target, args, **_kwargs):
            self.target = target
            self.args = args

        def start(self):
            try:
                self.target(*self.args)
            except RuntimeError:
                pass

    def failing_runner(task_id, video_path, step):
        seen_paths.append(video_path)
        raise RuntimeError("boom")

    app = Flask(__name__)
    app.register_blueprint(create_task_blueprint(
        store, output_dir, analysis_runner=failing_runner,
        semantic_runner=Mock(), generic_runner=Mock(), map_steps=Mock(),
        thread_factory=InlineThread, upload_root=tmp_path,
    ))
    client = app.test_client()

    resp = client.post(
        "/api/analyze/async",
        data={"video": (io.BytesIO(b"video-bytes"), "demo.mp4")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    assert len(seen_paths) == 1
    assert not list(output_dir.glob("upload_*"))

    # JSON videoPath must NOT be deleted after worker runs
    uploaded_video = tmp_path / "keep_me.mp4"
    uploaded_video.write_bytes(b"keep")
    resp_json = client.post("/api/analyze/async", json={"videoPath": str(uploaded_video)})
    assert resp_json.status_code == 200
    assert uploaded_video.exists()
