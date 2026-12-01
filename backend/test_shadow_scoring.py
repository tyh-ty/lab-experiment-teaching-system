"""End-to-end tests for silent shadow-scoring persistence and the internal QA flywheel."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
from flask import Flask
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
TOOLS_DIR = BACKEND_DIR.parent / "tools"
for p in (BACKEND_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from analysis_tasks import AnalysisTaskStore  # noqa: E402
import eval_teacher_agreement as eta  # noqa: E402
from experiment_api import create_experiment_blueprint, run_protocol_analysis  # noqa: E402
from experiment_evaluation import build_protocol  # noqa: E402
import export_shadow_audit_batch as esab  # noqa: E402
import verify_release_gate as vrg  # noqa: E402


def _write_test_video(path: Path, frame: np.ndarray, frames: int = 25) -> Path:
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path


def _microscope_observations():
    return {
        "observations": [
            {"id": "1", "label": "handle_equipment", "start": 0.0, "end": 1.2, "confidence": 0.9},
            {"id": "2", "label": "microscope_operate", "start": 1.2, "end": 3.0, "confidence": 0.9},
            {"id": "3", "label": "observe_result", "start": 0.5, "end": 3.8, "confidence": 0.9},
            {"id": "4", "label": "write_record", "start": 3.8, "end": 4.8, "confidence": 0.9},
        ],
        "modelInfo": {"modelId": "microscope-v5-wave5", "activeModel": "wave5_v5"},
    }


def test_shadow_scoring_persists_silently_and_preserves_full_auto_scoring(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    proto = build_protocol("microscope")

    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    for r in range(0, 160, 8):
        for c in range(0, 160, 8):
            if ((r // 8) + (c // 8)) % 2 == 0:
                sharp[r : r + 8, c : c + 8] = (230, 230, 230)
    black = np.full((160, 160, 3), 4, dtype=np.uint8)

    sharp_vid = _write_test_video(tmp_path / "sharp.mp4", sharp)
    black_vid = _write_test_video(tmp_path / "black.mp4", black)

    for tid, vid in (("t_sharp", sharp_vid), ("t_black", black_vid)):
        store.create(tid, video_path=str(vid), message="queued", protocol=proto)
        run_protocol_analysis(
            store,
            tid,
            str(vid),
            proto,
            observer=lambda *_a, **_kw: _microscope_observations(),
        )

    # 1. End-to-end auto scoring remains unblocked (no teacher_confirm gate).
    task_sharp = store.get("t_sharp")
    task_black = store.get("t_black")
    assert task_sharp["status"] == "completed"
    assert task_black["status"] == "completed"
    assert task_sharp["result"]["experimentEvaluation"]["requiresReview"] is False
    assert task_black["result"]["experimentEvaluation"]["requiresReview"] is False
    assert all(
        s["status"] != "teacher_confirm"
        for s in task_sharp["result"]["experimentEvaluation"]["steps"]
    )

    # 2. Shadow scoring rows capture quality proxy alerts silently.
    records = {r["taskId"]: r for r in store.list_shadow_records(protocol_id="microscope")}
    assert set(records.keys()) == {"t_sharp", "t_black"}
    assert records["t_sharp"]["qualityAttenuated"] is False
    assert records["t_black"]["qualityAttenuated"] is True
    assert records["t_black"]["minQualityProxyScore"] < 0.35
    assert records["t_sharp"]["modelId"] == "microscope-v5-wave5"

    # 3. Internal summary endpoint reports exact counts; internal /review flips audited flag.
    app = Flask(__name__)
    app.register_blueprint(create_experiment_blueprint(store, tmp_path))
    client = app.test_client()

    summary = client.get("/api/internal/shadow-scoring/summary").get_json()
    assert summary["totalRecords"] == 2
    assert summary["auditedRecords"] == 0
    assert summary["attenuatedRecords"] == 1
    assert summary["byExperiment"][0]["protocolId"] == "microscope"

    review_resp = client.post(
        "/api/analyze/experiment/t_black/review",
        json={"revision": 0, "steps": [{"stepId": "image", "score": 15}]},
    )
    assert review_resp.status_code == 200
    summary_after = client.get("/api/internal/shadow-scoring/summary").get_json()
    assert summary_after["auditedRecords"] == 1
    assert summary_after["unauditedRecords"] == 1


def test_shadow_scoring_failure_never_breaks_completed_task(tmp_path, monkeypatch):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    proto = build_protocol("microscope")
    sharp = np.full((120, 120, 3), 128, dtype=np.uint8)
    vid = _write_test_video(tmp_path / "vid.mp4", sharp)

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated shadow DB write failure")

    monkeypatch.setattr(store, "record_shadow_scoring", _boom)
    store.create("t_resilient", video_path=str(vid), message="queued", protocol=proto)
    run_protocol_analysis(
        store,
        "t_resilient",
        str(vid),
        proto,
        observer=lambda *_a, **_kw: _microscope_observations(),
    )
    task = store.get("t_resilient")
    assert task["status"] == "completed"
    assert isinstance(task["result"]["overallScore"], int)


def test_shadow_scoring_end_to_end_audit_flywheel_flips_gold_gate_to_pass(tmp_path):
    db_path = tmp_path / "analysis-tasks.sqlite3"
    store = AnalysisTaskStore(db_path)
    proto = build_protocol("microscope")

    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    for r in range(0, 160, 8):
        for c in range(0, 160, 8):
            if ((r // 8) + (c // 8)) % 2 == 0:
                sharp[r : r + 8, c : c + 8] = (230, 230, 230)
    black = np.full((160, 160, 3), 4, dtype=np.uint8)
    sharp_vid = _write_test_video(tmp_path / "sharp.mp4", sharp)
    black_vid = _write_test_video(tmp_path / "black.mp4", black)

    # Seed 12 shadow records: 3 quality-attenuated + 9 routine sharp videos.
    for i in range(12):
        tid = f"t_{i:02d}"
        vid = black_vid if i < 3 else sharp_vid
        store.create(tid, video_path=str(vid), message="queued", protocol=proto)
        run_protocol_analysis(
            store,
            tid,
            str(vid),
            proto,
            observer=lambda *_a, **_kw: _microscope_observations(),
        )

    # 1. Stratified risk-prioritized sampling of 10 items must include all 3 alerts + 7 routine.
    batch = esab.sample_shadow_batch(db_path, per_experiment=10, protocol_id="microscope")
    assert len(batch["items"]) == 10
    alerts = [it for it in batch["items"] if it["samplingReason"] == "quality_proxy_alert"]
    routines = [it for it in batch["items"] if it["samplingReason"] == "routine_sample"]
    assert len(alerts) == 3
    assert len(routines) == 7

    # 2. Simulate internal QA auditors filling step scores (exact agreement -> kappa=1.0, MAE=0.0).
    for item in batch["items"]:
        for step in item["teacher"]["steps"]:
            step["score"] = step["autoScore"]

    pairs = esab.convert_audited_batch_to_pairs(batch, db_path=db_path)
    assert len(pairs) == 10
    assert store.summarize_shadow_scoring()["auditedRecords"] == 10

    # 3. Run agreement evaluation & emit gold JSON -> verify_release_gate gold_set_qa_gate PASS!
    report = eta.evaluate_pairs(pairs, min_tasks_for_gate=10, kappa_gate=0.70, mae_gate=8.0)
    assert report["by_experiment"]["microscope"]["gate_status"] == "READY_AUTO"

    gold_dir = tmp_path / "gold"
    written = eta.export_gold_sets(pairs, report, gold_dir)
    assert len(written) == 1 and written[0].name == "microscope.json"

    fake_reg = tmp_path / "registry.json"
    fake_reg.write_text(
        json.dumps(
            {
                "microscope": {
                    "gold_set_path": str(written[0]),
                    "teacher_kappa_threshold": 0.70,
                    "max_overall_mae": 8.0,
                }
            }
        ),
        encoding="utf-8",
    )
    gate = vrg.check_gold_sets(registry_path=fake_reg, root_dir=tmp_path, min_samples=10)
    assert gate["status"] == "PASS"
    assert gate["details"]["verified"][0]["samples"] == 10
