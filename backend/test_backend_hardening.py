"""Tests for backend hardening: paths, ORT threads, OS single-instance lock, cross-model NMS, legacy scoring."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from analysis_tasks import InstanceAlreadyRunningError, SingleInstanceLock
from backend_helpers import (
    deduplicate_detections_nms,
    resolve_backend_paths,
    score_generic_step,
    score_semantic_step,
)
from inference_runtime import resolve_cpu_thread_config


def test_resolve_backend_paths_defaults_and_env_overrides(tmp_path):
    base = tmp_path / "backend"
    base.mkdir()
    model_dir, project_dir, weights_dir = resolve_backend_paths(base, env={})
    assert model_dir == base / "models" / "skeleton_models"
    assert project_dir == base
    assert weights_dir == base / "models"

    custom_model = tmp_path / "m"
    custom_proj = tmp_path / "p"
    custom_weights = tmp_path / "w"
    for d in (custom_model, custom_proj, custom_weights):
        d.mkdir()
    m, p, w = resolve_backend_paths(
        base,
        env={
            "LAB_MODEL_DIR": str(custom_model),
            "LAB_PROJECT_DIR": str(custom_proj),
            "LAB_WEIGHTS_DIR": str(custom_weights),
        },
    )
    assert (m, p, w) == (custom_model, custom_proj, custom_weights)


def test_resolve_backend_paths_fails_loudly_on_invalid_env(tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="LAB_MODEL_DIR"):
        resolve_backend_paths(tmp_path, env={"LAB_MODEL_DIR": str(missing)})
    with pytest.raises(FileNotFoundError, match="LAB_WEIGHTS_DIR"):
        resolve_backend_paths(tmp_path, env={"LAB_WEIGHTS_DIR": str(missing)})


def test_resolve_cpu_thread_config_env_and_fallback(monkeypatch):
    monkeypatch.delenv("LAB_ORT_INTRA_THREADS", raising=False)
    monkeypatch.delenv("LAB_ORT_INTER_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert resolve_cpu_thread_config() == (4, 1)

    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert resolve_cpu_thread_config() == (1, 1)

    monkeypatch.setenv("LAB_ORT_INTRA_THREADS", "6")
    monkeypatch.setenv("LAB_ORT_INTER_THREADS", "2")
    assert resolve_cpu_thread_config() == (6, 2)

    monkeypatch.setenv("LAB_ORT_INTRA_THREADS", "0")
    monkeypatch.setenv("LAB_ORT_INTER_THREADS", "bad")
    assert resolve_cpu_thread_config() == (1, 1)


def test_single_instance_lock_blocks_second_process_and_recovers_after_kill(tmp_path):
    lock_path = tmp_path / "analysis-tasks.lock"
    backend_dir = Path(__file__).resolve().parent
    holder_code = (
        "import sys, time; "
        f"sys.path.insert(0, {str(backend_dir)!r}); "
        "from analysis_tasks import SingleInstanceLock; "
        f"lock = SingleInstanceLock({str(lock_path)!r}); "
        "lock.acquire(); "
        "print('LOCKED', flush=True); "
        "time.sleep(30)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = proc.stdout.readline().strip()
        assert ready == "LOCKED", f"Holder failed: {proc.stderr.read()}"

        contender = SingleInstanceLock(lock_path)
        with pytest.raises(InstanceAlreadyRunningError, match=str(proc.pid)):
            contender.acquire()
    finally:
        proc.kill()
        proc.wait(timeout=10)

    # After abrupt termination, the OS releases the lock so a restart succeeds immediately.
    recovered = SingleInstanceLock(lock_path)
    for _ in range(10):
        try:
            recovered.acquire()
            break
        except InstanceAlreadyRunningError:
            time.sleep(0.05)
    assert recovered.locked
    recovered.release()
    assert not recovered.locked


def test_deduplicate_detections_nms_merges_overlapping_same_class_only():
    dets = [
        {"class": "dynamometer", "confidence": 0.92, "bbox": [10, 10, 110, 110]},
        {"class": "dynamometer", "confidence": 0.78, "bbox": [14, 12, 112, 108]},  # duplicate same target
        {"class": "dynamometer", "confidence": 0.85, "bbox": [220, 10, 320, 110]},  # adjacent second dynamometer
        {"class": "ruler", "confidence": 0.80, "bbox": [10, 10, 110, 110]},  # different class overlapping
    ]
    kept = deduplicate_detections_nms(dets, iou_thresh=0.45)
    assert len(kept) == 3
    dyna = [d for d in kept if d["class"] == "dynamometer"]
    assert len(dyna) == 2
    assert {d["confidence"] for d in dyna} == {0.92, 0.85}
    assert any(d["class"] == "ruler" for d in kept)


def test_legacy_step_scoring_removes_automatic_60_floor():
    missed = score_semantic_step(
        seen=False, duration=0, order_ok=True, cycle_count=2,
        experiment="spring", state="S1_ZEROING",
    )
    assert missed["score"] == 0
    assert missed["status"] == "missing"

    # Weakest observed step (too long, out of order, missing equipment) must NOT get 60+ floor.
    weak = score_semantic_step(
        seen=True, duration=45.0, order_ok=False, cycle_count=0,
        experiment="spring", state="S1_ZEROING",
        seen_objects=[], expected_objects=["dynamometer", "ruler"],
    )
    assert 0 < weak["score"] < 60
    assert weak["status"] == "error"

    strong = score_semantic_step(
        seen=True, duration=12.0, order_ok=True, cycle_count=2,
        experiment="spring", state="S1_ZEROING",
        seen_objects=["dynamometer"], expected_objects=["dynamometer", "ruler"],
    )
    assert strong["score"] == 100
    assert strong["status"] == "correct"

    weak_generic = score_generic_step(
        matched=True, match_degraded=True, dur_bonus=5, dur_comment="时长偏长",
        obj_bonus=-8, obj_comment="（未检测到预期器材）", hand_penalty=-10,
    )
    assert 0 < weak_generic["score"] < 60
