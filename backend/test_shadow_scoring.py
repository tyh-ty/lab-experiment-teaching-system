"""Adversarial & end-to-end tests for hardened shadow-scoring, anti-false-PASS gates, and blind QA audits."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sqlite3
import sys

import cv2
from flask import Flask
import numpy as np
import pytest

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
            {"id": "1", "label": "handle_equipment", "start": 0.0, "end": 8.0, "confidence": 0.9},
            {"id": "2", "label": "microscope_operate", "start": 8.0, "end": 20.0, "confidence": 0.9},
            {"id": "3", "label": "observe_result", "start": 20.0, "end": 30.0, "confidence": 0.9},
            {"id": "4", "label": "write_record", "start": 30.0, "end": 38.0, "confidence": 0.9},
        ],
        "modelInfo": {"modelId": "microscope-v5-wave5", "activeModel": "wave5_v5"},
    }


def _titration_observations():
    return {
        "observations": [
            {"id": "1", "label": "pour_transfer", "start": 0.0, "end": 1.0, "confidence": 0.9},
            {"id": "2", "label": "drip_titrate", "start": 1.0, "end": 4.2, "confidence": 0.9},
            {"id": "3", "label": "read_instrument", "start": 4.2, "end": 4.6, "confidence": 0.9},
            {"id": "4", "label": "write_record", "start": 4.6, "end": 5.0, "confidence": 0.9},
        ],
        "modelInfo": {"modelId": "wetlab-v5-wave4", "activeModel": "wave4_v5"},
    }


def _sharp_frame() -> np.ndarray:
    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    for r in range(0, 160, 8):
        for c in range(0, 160, 8):
            if ((r // 8) + (c // 8)) % 2 == 0:
                sharp[r : r + 8, c : c + 8] = (230, 230, 230)
    return sharp


def test_shadow_scoring_separates_attenuated_vs_alert_and_isolates_partial_reviews(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    mic_proto = build_protocol("microscope")
    tit_proto = build_protocol("titration")

    sharp_vid = _write_test_video(tmp_path / "sharp.mp4", _sharp_frame())
    black_vid = _write_test_video(tmp_path / "black.mp4", np.full((160, 160, 3), 4, dtype=np.uint8))
    flat_tit_vid = _write_test_video(
        tmp_path / "flat_titration.mp4", np.full((120, 120, 3), (220, 220, 220), dtype=np.uint8)
    )

    store.create("t_sharp", video_path=str(sharp_vid), message="queued", protocol=mic_proto)
    run_protocol_analysis(store, "t_sharp", str(sharp_vid), mic_proto, observer=lambda *_a, **_kw: _microscope_observations())
    store.create("t_black", video_path=str(black_vid), message="queued", protocol=mic_proto)
    run_protocol_analysis(store, "t_black", str(black_vid), mic_proto, observer=lambda *_a, **_kw: _microscope_observations())
    store.create("t_tit", video_path=str(flat_tit_vid), message="queued", protocol=tit_proto)
    run_protocol_analysis(store, "t_tit", str(flat_tit_vid), tit_proto, observer=lambda *_a, **_kw: _titration_observations())

    # Incomplete task with a shadow row must be ignored by the sampler.
    store.create("t_incomplete", video_path=str(tmp_path / "inc.mp4"), message="running", protocol=mic_proto)
    store.record_shadow_scoring("t_incomplete", store.get("t_sharp")["result"]["experimentEvaluation"], video_path=str(tmp_path / "inc.mp4"))

    recs = {r["taskId"]: r for r in store.list_shadow_records(limit=10)}
    assert recs["t_sharp"]["qualityAttenuated"] is False and recs["t_sharp"]["qualityAlert"] is False
    assert recs["t_black"]["qualityAttenuated"] is True and recs["t_black"]["qualityAlert"] is True
    assert recs["t_tit"]["qualityAttenuated"] is False and recs["t_tit"]["qualityAlert"] is True

    # Empty or partial /review must NEVER mark shadow record as formally QA-audited.
    app = Flask(__name__)
    app.register_blueprint(create_experiment_blueprint(store, tmp_path))
    client = app.test_client()
    assert client.post("/api/analyze/experiment/t_black/review", json={"revision": 0, "steps": []}).status_code == 200
    assert (
        client.post(
            "/api/analyze/experiment/t_black/review",
            json={"revision": 1, "steps": [{"stepId": "image", "score": 15}]},
        ).status_code
        == 200
    )

    summary = client.get("/api/internal/shadow-scoring/summary").get_json()
    assert summary["auditedRecords"] == 0
    assert summary["committedAuditCount"] == 0

    # Sampler only returns completed tasks (excludes t_incomplete).
    batch = esab.sample_shadow_batch(tmp_path / "tasks.sqlite3", per_experiment=10, protocol_id="microscope")
    assert {it["taskId"] for it in batch["items"]} == {"t_sharp", "t_black"}


def test_p0_blocks_split_source_counts_degenerate_kappa_shell_gold_and_legacy_review_leak(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    proto = build_protocol("microscope")
    vid = _write_test_video(tmp_path / "single.mp4", _sharp_frame())
    store.create("t_one", video_path=str(vid), message="queued", protocol=proto)
    run_protocol_analysis(store, "t_one", str(vid), proto, observer=lambda *_a, **_kw: _microscope_observations())
    auto_ev = store.get("t_one")["result"]["experimentEvaluation"]

    # P0-1: Split-source gaming (10 tasks on 1 video w/ steps but no overall + 9 other videos w/o steps and 1 w/ overall).
    no_overall = copy.deepcopy(auto_ev)
    no_overall["overallScore"] = None
    no_steps = copy.deepcopy(auto_ev)
    for s in no_steps["steps"]:
        s["id"] = f"bogus_{s['id']}"
    split_pairs = [
        {"taskId": f"s_{i}", "videoPath": str(vid), "auto": no_overall, "teacher": copy.deepcopy(no_overall)}
        for i in range(10)
    ] + [
        {
            "taskId": f"m_{i}",
            "videoPath": str(tmp_path / f"other_{i}.mp4"),
            "auto": auto_ev if i == 0 else no_overall,
            "teacher": no_steps,
        }
        for i in range(9)
    ]
    rep_split = eta.evaluate_pairs(split_pairs, min_tasks_for_gate=10)
    assert rep_split["by_experiment"]["microscope"]["n_unique_videos"] == 0
    assert rep_split["by_experiment"]["microscope"]["gate_status"] == "INSUFFICIENT_DATA"

    # P0-2: Degenerate single-class all-full kappa (pe=1.0 -> kappa=None -> INSUFFICIENT_DATA -> gate FAIL).
    all_full_pairs = [
        {"taskId": f"full_{i}", "videoPath": str(tmp_path / f"v_{i}.mp4"), "auto": auto_ev, "teacher": copy.deepcopy(auto_ev)}
        for i in range(10)
    ]
    rep_deg = eta.evaluate_pairs(all_full_pairs, min_tasks_for_gate=10)
    assert rep_deg["by_experiment"]["microscope"]["step_kappa_3tier"] is None
    assert rep_deg["by_experiment"]["microscope"]["gate_status"] == "INSUFFICIENT_DATA"
    gold_deg = eta.export_gold_sets(all_full_pairs, rep_deg, tmp_path / "gold_deg")[0]
    reg_deg = tmp_path / "reg_deg.json"
    reg_deg.write_text(json.dumps({"microscope": {"gold_set_path": str(gold_deg)}}), encoding="utf-8")
    assert vrg.check_gold_sets(registry_path=reg_deg, root_dir=tmp_path, min_samples=10)["status"] == "FAIL"

    # P0-3: Minimal shell gold file omitting samples/n_steps_paired/gate_status must FAIL.
    shell_gold = tmp_path / "shell.json"
    shell_gold.write_text(
        json.dumps({"reviewed_tasks": 10, "kappa_3tier": 1.0, "overall_mae": 0.0}),
        encoding="utf-8",
    )
    reg_shell = tmp_path / "reg_shell.json"
    reg_shell.write_text(json.dumps({"microscope": {"gold_set_path": str(shell_gold)}}), encoding="utf-8")
    gate_shell = vrg.check_gold_sets(registry_path=reg_shell, root_dir=tmp_path, min_samples=10)
    assert gate_shell["status"] == "FAIL"
    assert any("missing required 'samples'" in e for e in gate_shell["errors"])

    # P0-4: CLI `--json` must NOT pull legacy analysis_task_reviews from SQLite.
    store.save_review("t_one", auto_ev, expected_revision=0)
    empty_json = tmp_path / "qa_pairs.json"
    empty_json.write_text("[]", encoding="utf-8")
    out_report = tmp_path / "rep.json"
    out_md = tmp_path / "rep.md"
    old_argv = sys.argv
    try:
        sys.argv = [
            "eval_teacher_agreement.py",
            "--db",
            str(tmp_path / "tasks.sqlite3"),
            "--json",
            str(empty_json),
            "--out-json",
            str(out_report),
            "--out-md",
            str(out_md),
        ]
        eta.main()
    finally:
        sys.argv = old_argv
    cli_rep = json.loads(out_report.read_text(encoding="utf-8"))
    assert cli_rep["overall"]["n_tasks"] == 0


def test_p1_rejects_overall_mismatch_stale_snapshot_conflicts_and_recovers_after_io_error(tmp_path, monkeypatch):
    db_path = tmp_path / "analysis-tasks.sqlite3"
    store = AnalysisTaskStore(db_path)
    proto = build_protocol("microscope")
    vid = _write_test_video(tmp_path / "v0.mp4", _sharp_frame())
    store.create("t_0", video_path=str(vid), message="queued", protocol=proto)
    run_protocol_analysis(store, "t_0", str(vid), proto, observer=lambda *_a, **_kw: _microscope_observations())

    # True blind form: zero leakage of auto scores, proxy alerts, or samplingReason.
    batch = esab.sample_shadow_batch(db_path, per_experiment=5, protocol_id="microscope")
    item0 = batch["items"][0]
    for forbidden in ("auto", "qualityAttenuated", "qualityAlert", "minQualityProxyScore", "samplingReason"):
        assert forbidden not in item0
    assert all("autoScore" not in s for s in item0["teacher"]["steps"])
    assert batch["auditManifest"]["t_0"]["samplingReason"] == "routine_sample"

    # P1-1: Explicit overallScore contradicting production _with_totals() is rejected.
    bad_overall = copy.deepcopy(batch)
    for s in bad_overall["items"][0]["teacher"]["steps"]:
        s["score"] = 0
    bad_overall["items"][0]["teacher"]["overallScore"] = 100
    with pytest.raises(ValueError, match="does not match production total"):
        esab.convert_audited_batch_to_pairs(bad_overall, db_path=db_path)

    # P1-2: Commit valid audit, verify idempotent retry succeeds, conflicting second audit is rejected.
    good = copy.deepcopy(batch)
    for s in good["items"][0]["teacher"]["steps"]:
        s["score"] = s["maxScore"]
    pairs = esab.convert_audited_batch_to_pairs(good, db_path=db_path, manifest=batch["auditManifest"])
    assert len(pairs) == 1 and pairs[0]["samplingReason"] == "routine_sample"

    # Identical retry is idempotent.
    assert len(esab.convert_audited_batch_to_pairs(good, db_path=db_path, manifest=batch["auditManifest"])) == 1

    # Conflicting annotation from another auditor fails instead of silently overwriting.
    conflict = copy.deepcopy(good)
    conflict["items"][0]["teacher"]["steps"][0]["score"] = 0
    with pytest.raises(ValueError, match="conflicting QA audit"):
        esab.convert_audited_batch_to_pairs(conflict, db_path=db_path, manifest=batch["auditManifest"])

    # P1-3: Re-scoring task changes snapshot_sha256 -> resets audited=0 and rejects stale form.
    modified_ev = copy.deepcopy(store.get("t_0")["result"]["experimentEvaluation"])
    modified_ev["overallScore"] = 50
    store.record_shadow_scoring("t_0", modified_ev, video_path=str(vid))
    rec_after = next(r for r in store.list_shadow_records(protocol_id="microscope") if r["taskId"] == "t_0")
    assert rec_after["audited"] is False
    with pytest.raises(ValueError, match="stale audit snapshot"):
        esab.convert_audited_batch_to_pairs(good, db_path=db_path, manifest=batch["auditManifest"])

    # P1-4: Inject file-write failure during CLI --import-audited -> DB commit survives & re-export restores samplingReason.
    fresh_batch = esab.sample_shadow_batch(db_path, per_experiment=5, protocol_id="microscope")
    for s in fresh_batch["items"][0]["teacher"]["steps"]:
        s["score"] = s["maxScore"]
    batch_file = tmp_path / "fresh_batch.json"
    batch_file.write_text(
        json.dumps({k: v for k, v in fresh_batch.items() if k != "auditManifest"}), encoding="utf-8"
    )
    esab._manifest_sidecar_path(batch_file).write_text(
        json.dumps({"auditManifest": fresh_batch["auditManifest"]}), encoding="utf-8"
    )

    def _fail_write(*_a, **_kw):
        raise OSError("simulated disk full during pairs write")

    monkeypatch.setattr(esab, "_atomic_write_json", _fail_write)
    old_argv = sys.argv
    try:
        sys.argv = [
            "export_shadow_audit_batch.py",
            "--db",
            str(db_path),
            "--import-audited",
            str(batch_file),
            "--force-overwrite",
            "--out",
            str(tmp_path / "pairs_out.json"),
        ]
        with pytest.raises(OSError, match="disk full"):
            esab.main()
    finally:
        sys.argv = old_argv
    monkeypatch.undo()

    recovered = store.export_committed_shadow_qa_pairs(protocol_id="microscope")
    assert len(recovered) == 1
    assert recovered[0]["taskId"] == "t_0"
    assert recovered[0]["samplingReason"] == "routine_sample"
    assert recovered[0]["snapshotSha256"] == fresh_batch["items"][0]["snapshotSha256"]


def test_p2_legacy_db_migration_backfill_and_full_blind_flywheel_passes(tmp_path):
    db_path = tmp_path / "analysis-tasks.sqlite3"
    store = AnalysisTaskStore(db_path)
    mic_proto = build_protocol("microscope")
    tit_proto = build_protocol("titration")
    sharp = _sharp_frame()
    black = np.full((160, 160, 3), 4, dtype=np.uint8)
    flat_tit = np.full((120, 120, 3), (220, 220, 220), dtype=np.uint8)

    # Seed 15 high-volume titration videos + 12 distinct microscope videos (3 blackout + 9 sharp).
    for i in range(15):
        v = _write_test_video(tmp_path / f"tit_{i:02d}.mp4", flat_tit)
        store.create(f"tit_{i:02d}", video_path=str(v), message="queued", protocol=tit_proto)
        run_protocol_analysis(store, f"tit_{i:02d}", str(v), tit_proto, observer=lambda *_a, **_kw: _titration_observations())

    for i in range(12):
        fname = f"mic_black_{i:02d}.mp4" if i < 3 else f"mic_sharp_{i:02d}.mp4"
        v = _write_test_video(tmp_path / fname, black if i < 3 else sharp)
        store.create(f"mic_{i:02d}", video_path=str(v), message="queued", protocol=mic_proto)
        run_protocol_analysis(store, f"mic_{i:02d}", str(v), mic_proto, observer=lambda *_a, **_kw: _microscope_observations())

    # Simulate legacy DB state: titration mistakenly marked quality_attenuated=1, quality_alert=0, legacy audited=1 w/o shadow_qa_audits.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE shadow_scoring_logs SET quality_attenuated = 1, quality_alert = 0, audited = 1 WHERE protocol_id = 'titration'"
        )
    # Re-opening store reconciles legacy flags automatically.
    reopened = AnalysisTaskStore(db_path)
    tit_recs = reopened.list_shadow_records(protocol_id="titration", limit=20)
    assert all(r["qualityAttenuated"] is False for r in tit_recs)
    assert all(r["qualityAlert"] is True for r in tit_recs)
    assert all(r["audited"] is False for r in tit_recs)

    # Stratified blind sampling covers both protocols without starvation.
    batch = esab.sample_shadow_batch(db_path, per_experiment=10)
    mic_items = [it for it in batch["items"] if it["protocolId"] == "microscope"]
    tit_items = [it for it in batch["items"] if it["protocolId"] == "titration"]
    assert len(mic_items) == 10
    assert len(tit_items) == 10
    mic_reasons = [batch["auditManifest"][it["taskId"]]["samplingReason"] for it in mic_items]
    assert mic_reasons.count("quality_proxy_alert") == 3
    assert mic_reasons.count("routine_sample") == 7

    # Independent blind scoring based strictly on inspecting the video asset (no model fields on form).
    mic_batch = {"items": mic_items}
    for item in mic_batch["items"]:
        is_blackout_video = "mic_black_" in Path(item["videoPath"]).name
        for step in item["teacher"]["steps"]:
            if is_blackout_video and step["id"] == "image":
                step["score"] = round(step["maxScore"] * 0.6)
            else:
                step["score"] = step["maxScore"]

    pairs = esab.convert_audited_batch_to_pairs(mic_batch, db_path=db_path, manifest=batch["auditManifest"])
    report = eta.evaluate_pairs(pairs, min_tasks_for_gate=10, kappa_gate=0.70, mae_gate=8.0)
    mic_rep = report["by_experiment"]["microscope"]
    assert mic_rep["n_unique_videos"] == 10
    assert mic_rep["n_valid_paired_tasks"] == 10
    assert mic_rep["n_steps_paired"] >= 40
    assert mic_rep["step_kappa_3tier"] == 1.0  # Non-degenerate: both 'full' and 'partial' tiers present!
    assert mic_rep["gate_status"] == "READY_AUTO"

    gold_path = eta.export_gold_sets(pairs, report, tmp_path / "gold")[0]
    reg = tmp_path / "registry.json"
    reg.write_text(
        json.dumps(
            {
                "microscope": {
                    "gold_set_path": str(gold_path),
                    "teacher_kappa_threshold": 0.70,
                    "max_overall_mae": 8.0,
                }
            }
        ),
        encoding="utf-8",
    )
    gate = vrg.check_gold_sets(registry_path=reg, root_dir=tmp_path, min_samples=10)
    assert gate["status"] == "PASS"
    assert gate["details"]["verified"][0]["unique_videos"] == 10
