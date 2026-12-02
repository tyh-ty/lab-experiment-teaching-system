"""Unit tests for Batch 2 maturity features:
- Anti-loop requeue cap & protocol persistence on restart recovery
- Retention cleanup protecting active tasks
- Lightweight CV quality proxies (microscope focus & titration color shift)
- Release gate negative checks (env drift & gold-set minimum sample count)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
TOOLS_DIR = ROOT_DIR / "tools"
for p in (str(BACKEND_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analysis_tasks import AnalysisTaskStore
from cleanup_analysis_tasks import cleanup_storage
from experiment_api import resume_recoverable_tasks
from experiment_evaluation import build_protocol, evaluate_experiment
from quality_proxies import (
    assess_microscope_image_frames,
    assess_titration_color_shift_frames,
    enrich_evaluation_with_quality_proxies,
)
import verify_release_gate as vrg


class _InlineThread:
    def __init__(self, *, target, args=(), daemon=True):
        self._target = target
        self._args = args

    def start(self):
        self._target(*self._args)


def test_requeue_interrupted_enforces_max_one_auto_retry_and_preserves_protocol(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"fake-video")
    proto = build_protocol("titration")

    store.create("t_crash", video_path=str(video), message="queued", protocol=proto)
    store.interrupt_incomplete()

    ran = []

    def fake_runner(task_id, vpath, protocol):
        ran.append((task_id, vpath, protocol["id"]))

    # First restart: auto-requeues once with persisted protocol.
    resumed_1 = resume_recoverable_tasks(store, fake_runner, thread_factory=_InlineThread)
    assert resumed_1 == ["t_crash"]
    assert ran == [("t_crash", str(video), "titration")]

    # Simulate the same poison video crashing the backend a second time.
    store.interrupt_incomplete()
    assert store.find_recoverable_interrupted() == []
    assert store.requeue_interrupted("t_crash") is False
    task = store.get("t_crash")
    assert task["status"] == "interrupted"
    assert "上限" in task["message"]


def test_cleanup_storage_protects_active_tasks_and_removes_expired(tmp_path):
    db_path = tmp_path / "analysis-tasks.sqlite3"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    store = AnalysisTaskStore(db_path)

    active_vid = upload_dir / "active.mp4"
    old_vid = upload_dir / "old.mp4"
    active_vid.write_bytes(b"a" * 2048)
    old_vid.write_bytes(b"b" * 4096)

    store.create("t_active", video_path=str(active_vid))
    store.create("t_done", video_path=str(old_vid))
    store.update("t_done", status="completed", progress=100, result={"ok": True})

    orphan_result = db_path.parent / "task-results" / "orphan.json"
    orphan_result.write_text("{}", encoding="utf-8")

    old_cache = db_path.parent / "experiment-inference" / "t_done"
    active_cache = db_path.parent / "experiment-inference" / "t_active"
    old_cache.mkdir(parents=True)
    active_cache.mkdir(parents=True)
    (old_cache / "tmp.bin").write_bytes(b"x" * 1024)
    (active_cache / "tmp.bin").write_bytes(b"y" * 1024)

    old_ts = time.time() - 45 * 86400
    for target in (active_vid, old_vid, orphan_result, old_cache, active_cache):
        os.utime(target, (old_ts, old_ts))

    dry = cleanup_storage(db_path=db_path, upload_dir=upload_dir, max_age_days=30, dry_run=True)
    assert len(dry["removedUploads"]) == 1
    assert old_vid.is_file()

    real = cleanup_storage(db_path=db_path, upload_dir=upload_dir, max_age_days=30, dry_run=False)
    assert active_vid.is_file()
    assert not old_vid.is_file()
    assert not orphan_result.is_file()
    assert not old_cache.exists()
    assert active_cache.is_dir()
    assert real["freedBytes"] >= 4096

    # Unaudited completed shadow-scoring video must also be protected until formally QA-audited.
    shadow_vid = upload_dir / "unaudited_shadow.mp4"
    shadow_vid.write_bytes(b"s" * 2048)
    os.utime(shadow_vid, (old_ts, old_ts))
    proto = build_protocol("microscope")
    ev = evaluate_experiment(proto, [])
    store.create("t_shadow_keep", video_path=str(shadow_vid), message="queued", protocol=proto)
    store.record_shadow_scoring("t_shadow_keep", ev, video_path=str(shadow_vid))
    store.update("t_shadow_keep", status="completed", progress=100, result={"experimentEvaluation": ev}, message="done")

    kept = cleanup_storage(db_path=db_path, upload_dir=upload_dir, max_age_days=30, dry_run=False)
    assert shadow_vid.is_file()
    assert kept["protectedShadowVideos"] == 1

    # Once formally committed to shadow_qa_audits, expired video becomes eligible for cleanup.
    store.commit_shadow_qa_audits(
        [{"taskId": "t_shadow_keep", "protocolId": "microscope", "videoPath": str(shadow_vid), "auto": ev, "teacher": ev}]
    )
    cleaned = cleanup_storage(db_path=db_path, upload_dir=upload_dir, max_age_days=30, dry_run=False)
    assert not shadow_vid.is_file()
    assert cleaned["protectedShadowVideos"] == 0

    # Fail-closed check: corrupt/unreadable DB MUST abort cleanup without deleting any uploads.
    corrupt_db = tmp_path / "corrupt.sqlite3"
    corrupt_db.write_bytes(b"not-a-valid-sqlite-database")
    survivor = upload_dir / "survivor.mp4"
    survivor.write_bytes(b"z" * 1024)
    os.utime(survivor, (old_ts, old_ts))
    try:
        cleanup_storage(db_path=corrupt_db, upload_dir=upload_dir, max_age_days=30, dry_run=False)
        assert False, "Expected RuntimeError when DB cannot be read"
    except RuntimeError:
        pass
    assert survivor.is_file()


def test_quality_proxies_distinguish_sharp_vs_black_microscope_and_titration_color_shift(tmp_path):
    # 1. Microscope sharp synthetic checkerboard vs black frame
    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    for r in range(0, 160, 8):
        for c in range(0, 160, 8):
            if ((r // 8) + (c // 8)) % 2 == 0:
                sharp[r : r + 8, c : c + 8] = (230, 230, 230)
    black = np.full((160, 160, 3), 4, dtype=np.uint8)

    p_sharp = assess_microscope_image_frames([sharp, sharp, sharp])
    p_black = assess_microscope_image_frames([black, black, black])
    # Realistic textured frame blurred heavily (sigma=8) must trigger severeDefocus attenuation (<0.35).
    grad = np.tile(np.linspace(30, 220, 160, dtype=np.uint8), (160, 1))
    defocused = cv2.GaussianBlur(cv2.merge([grad, grad, grad]), (0, 0), 8.0)
    p_defocus = assess_microscope_image_frames([defocused, defocused, defocused])
    assert p_sharp is not None and p_sharp["score"] >= 0.85
    assert p_black is not None and p_black["score"] <= 0.25
    assert p_defocus is not None and p_defocus["score"] < 0.35
    assert p_defocus["details"]["severeDefocus"] is True

    # Write a tiny real black mp4 video to verify end-to-end conservative score attenuation.
    vid = tmp_path / "black_microscope.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (160, 160))
    for _ in range(30):
        writer.write(black)
    writer.release()

    proto = build_protocol("microscope")
    ev = evaluate_experiment(
        proto,
        [
            {"id": "1", "label": "handle_equipment", "start": 0.0, "end": 6.0, "confidence": 0.9},
            {"id": "2", "label": "microscope_operate", "start": 6.0, "end": 16.0, "confidence": 0.9},
            {"id": "3", "label": "observe_result", "start": 0.5, "end": 5.5, "confidence": 0.9},
            {"id": "4", "label": "write_record", "start": 17.0, "end": 22.0, "confidence": 0.9},
        ],
    )
    orig_image_score = next(s["score"] for s in ev["steps"] if s["id"] == "image")
    enriched = enrich_evaluation_with_quality_proxies(ev, vid)
    img_step = next(s for s in enriched["steps"] if s["id"] == "image")
    assert img_step["qualityProxy"]["kind"] == "microscope_focus"
    assert img_step["score"] < orig_image_score

    # 2. Titration clear-to-pink shift vs constant clear frames
    clear_frame = np.full((120, 120, 3), (220, 220, 220), dtype=np.uint8)
    pink_frame = np.full((120, 120, 3), (180, 110, 235), dtype=np.uint8)  # BGR pink/magenta
    p_shift = assess_titration_color_shift_frames([clear_frame] * 4 + [pink_frame] * 4)
    p_flat = assess_titration_color_shift_frames([clear_frame] * 8)
    assert p_shift is not None and p_shift["score"] >= 0.85
    assert p_flat is not None and p_flat["score"] < 0.60


def test_release_gate_catches_env_drift_and_small_gold_set(tmp_path):
    # 1. Env drift check
    drifted_cmd = tmp_path / "start-demo.cmd"
    drifted_cmd.write_text(
        'if not defined LAB_ENABLE_SPECIALISTS set "LAB_ENABLE_SPECIALISTS=1"\n'
        'if not defined LAB_WETLAB_MODEL set "LAB_WETLAB_MODEL=wave2_heads"\n',
        encoding="utf-8",
    )
    env_res = vrg.check_start_demo_env_parity(start_demo_path=drifted_cmd)
    assert env_res["status"] == "FAIL"
    assert any("titration" in err for err in env_res["errors"])

    # 2. Small gold-set shell check (< 10 samples must fail)
    fake_reg = tmp_path / "registry.json"
    gold_file = tmp_path / "gold.json"
    gold_file.write_text(
        json.dumps({"samples": [{"id": 1}, {"id": 2}], "kappa_3tier": 1.0, "overall_mae": 0.0}),
        encoding="utf-8",
    )
    fake_reg.write_text(
        json.dumps({"titration": {"gold_set_path": str(gold_file), "teacher_kappa_threshold": 0.7}}),
        encoding="utf-8",
    )
    gold_res = vrg.check_gold_sets(registry_path=fake_reg, root_dir=tmp_path, min_samples=10)
    assert gold_res["status"] == "FAIL"
    assert any("minimum required: 10" in err for err in gold_res["errors"])
