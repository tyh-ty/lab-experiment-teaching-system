"""Unit tests for FineDiving-style pendulum substage temporal alignment."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

import step_quality_alignment as sqa


def _make_synthetic_step(
    rng: np.random.Generator,
    n_frames: int,
    dg: int = 32,
    dh: int = 16,
    subspace_offset: int = 0,
    with_hand: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth 3-substage synthetic feature trajectory in a dedicated subspace."""
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    g = np.zeros((n_frames, dg), dtype=np.float32)
    h = np.zeros((n_frames, dh), dtype=np.float32)
    # 3 smooth basis components evolving over [0, 1]
    base = subspace_offset % (dg - 4)
    g[:, base] = np.cos(np.pi * t)
    g[:, base + 1] = np.sin(np.pi * t)
    g[:, base + 2] = 0.5 * np.cos(2.0 * np.pi * t)
    g[:, base + 3] = 0.5 * np.sin(2.0 * np.pi * t)
    g += 0.01 * rng.standard_normal((n_frames, dg)).astype(np.float32)

    hbase = subspace_offset % (dh - 2)
    h[:, hbase] = np.cos(np.pi * t)
    h[:, hbase + 1] = np.sin(np.pi * t)
    h += 0.01 * rng.standard_normal((n_frames, dh)).astype(np.float32)

    present = np.ones((n_frames,), dtype=bool) if with_hand else np.zeros((n_frames,), dtype=bool)
    return g, h, present


def _make_synthetic_bank() -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(42)
    raw_by_action: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    by_action: dict[str, list[dict]] = {}
    for idx, action in enumerate(sqa.PENDULUM_ACTIONS):
        g, h, p = _make_synthetic_step(rng, n_frames=36, dg=40, dh=20, subspace_offset=idx * 6)
        raw_by_action[action] = (g, h, p)
        g_res, h_res, p_res = sqa.resample_step_features(g, h, p)
        by_action[action] = [
            {
                "exemplar_id": f"synth_{action}#1",
                "video_id": f"synth_{action}",
                "action": action,
                "global": g_res,
                "hand": h_res,
                "present": p_res,
            }
        ]
    return {"version": "test-v1", "by_action": by_action}, raw_by_action


def test_substage_names_cover_all_five_pendulum_steps():
    assert set(sqa.STEP_SUBSTAGE_NAMES.keys()) == set(sqa.PENDULUM_ACTIONS)
    for action, stages in sqa.STEP_SUBSTAGE_NAMES.items():
        assert len(stages) == 3, action
        assert all(isinstance(name, str) and name.strip() for name in stages)


def test_self_alignment_score_is_near_one():
    bank, raw = _make_synthetic_bank()
    g, h, p = raw["measure_length"]
    result = sqa.align_step_sequence("measure_length", g, h, p, bank)
    assert result["dtwScore"] >= 0.999
    assert len(result["stageScores"]) == 3
    assert all(s >= 0.999 for s in result["stageScores"])
    assert result["level"] == "high"
    assert result["matchedExemplar"] == "synth_measure_length#1"


def test_time_stretched_sequence_preserves_high_alignment():
    bank, raw = _make_synthetic_bank()
    g, h, p = raw["release_timing"]
    # Nonlinear time warp (piecewise slow start, fast end) within Sakoe-Chiba band
    n = len(g)
    warped_t = np.power(np.linspace(0.0, 1.0, 48), 1.35) * (n - 1)
    lo = np.floor(warped_t).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (warped_t - lo)[:, None].astype(np.float32)
    g_warp = (1.0 - w) * g[lo] + w * g[hi]
    h_warp = (1.0 - w) * h[lo] + w * h[hi]
    p_warp = np.ones((48,), dtype=bool)

    result = sqa.align_step_sequence("release_timing", g_warp, h_warp, p_warp, bank)
    assert result["dtwScore"] >= 0.92


def test_cross_step_mismatch_has_clear_margin():
    bank, raw = _make_synthetic_bank()
    g, h, p = raw["measure_diameter"]
    same = sqa.align_step_sequence("measure_diameter", g, h, p, bank)["dtwScore"]
    cross = sqa.align_step_sequence("observe_timing", g, h, p, bank)["dtwScore"]
    assert same - cross >= 0.15


def test_no_hand_and_short_segments_are_safe():
    bank, raw = _make_synthetic_bank()
    g, h, _ = raw["observe_timing"]

    # All no-hand frames + NaN/Inf in unused hand array -> degrades cleanly to pure global
    h_bad = np.full_like(h, np.nan)
    p_none = np.zeros((len(g),), dtype=bool)
    res_no_hand = sqa.align_step_sequence("observe_timing", g, h_bad, p_none, bank)
    assert math.isfinite(res_no_hand["dtwScore"])
    assert all(math.isfinite(s) for s in res_no_hand["stageScores"])
    assert res_no_hand["dtwScore"] >= 0.999
    assert res_no_hand["handRatio"] == 0.0

    # Short segments (< 3 frames): 0, 1, 2 frames
    for n_short in (0, 1, 2):
        res_short = sqa.align_step_sequence(
            "write_record",
            g[:n_short],
            h[:n_short],
            p_none[:n_short],
            bank,
        )
        assert res_short["shortSegment"] is True
        assert res_short["level"] == "low"
        assert math.isfinite(res_short["dtwScore"])
        assert all(math.isfinite(s) for s in res_short["stageScores"])


def test_evaluate_pendulum_alignment_returns_mechanics_step_ids_and_hints():
    bank, raw = _make_synthetic_bank()
    g_len, h_len, p_len = raw["measure_length"]
    g_rel, h_rel, p_rel = raw["release_timing"]
    dino = {
        "global": np.concatenate([g_len, g_rel], axis=0),
        "hand": np.concatenate([h_len, h_rel], axis=0),
        "present": np.concatenate([p_len, p_rel], axis=0),
    }
    observations = [
        {"label": "measure_length", "start": 0.0, "end": len(g_len) / 5.0},
        {"label": "release_timing", "start": len(g_len) / 5.0, "end": (len(g_len) + len(g_rel)) / 5.0},
        {"label": "write_record", "start": 0.0, "end": 0.2},  # 1 frame -> short safe fallback
    ]
    out = sqa.evaluate_pendulum_alignment(dino, observations, bank)
    assert set(out["steps"].keys()) == {"length", "release", "record"}
    assert out["steps"]["length"]["dtwScore"] >= 0.999
    assert out["steps"]["release"]["dtwScore"] >= 0.999
    assert out["steps"]["record"]["shortSegment"] is True
    for step_data in out["steps"].values():
        assert isinstance(step_data["hint"], str) and step_data["hint"].strip()


def test_packaged_exemplar_bank_is_compact_and_excludes_validation():
    bank_path = sqa.DEFAULT_EXEMPLAR_BANK
    assert bank_path.is_file(), f"Missing exemplar bank: {bank_path}"
    assert bank_path.stat().st_size < 2 * 1024 * 1024

    manifest = json.loads(sqa.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    val_ids = {
        Path(item["directory"]).name
        for item in manifest.get("extraDatasets", [])
        if str(item.get("role", "")).lower() == "validation"
    }
    bank = sqa.load_exemplar_bank(bank_path)
    for action in sqa.PENDULUM_ACTIONS:
        exemplars = bank["by_action"][action]
        assert len(exemplars) >= 1, action
        for ex in exemplars:
            assert ex["video_id"] not in val_ids


def test_predict_cli_default_step_alignment_flag(monkeypatch):
    import predict_universal_video as puv

    monkeypatch.delenv("LAB_PENDULUM_STEP_ALIGNMENT", raising=False)
    args_off = puv.build_parser().parse_args(
        ["--video", "v.mp4", "--work-dir", "w", "--allowed", "measure_length", "--pendulum-model", "fusion"]
    )
    assert args_off.step_alignment is False

    args_flag = puv.build_parser().parse_args(
        [
            "--video", "v.mp4", "--work-dir", "w", "--allowed", "measure_length",
            "--pendulum-model", "fusion", "--step-alignment",
        ]
    )
    assert args_flag.step_alignment is True

    monkeypatch.setenv("LAB_PENDULUM_STEP_ALIGNMENT", "1")
    args_env = puv.build_parser().parse_args(
        ["--video", "v.mp4", "--work-dir", "w", "--allowed", "measure_length", "--pendulum-model", "fusion"]
    )
    assert args_env.step_alignment is True


def test_pendulum_serving_predict_alignment_toggle_and_missing_bank_fallback(monkeypatch, tmp_path):
    import pendulum_round5_serving as prs

    fake_config = prs.RefitConfig(
        actions=["background", "measure_length", "measure_diameter", "release_timing", "observe_timing", "write_record"],
        blend_weight=0.5,
        temperature=1.0,
        smoothing_windows=1,
        minimum_confidence=0.3,
        minimum_segment_seconds=1.0,
    )
    n_frames = 50
    fake_frames = [tmp_path / f"frame_{i:06d}.jpg" for i in range(n_frames)]
    fake_times = np.arange(0, 10, dtype=np.float32) * 0.5 + 1.0
    fake_probs = np.full((len(fake_times), len(fake_config.actions)), 0.05, dtype=np.float32)
    fake_probs[:, 1] = 0.75  # measure_length
    rng = np.random.default_rng(7)
    fake_dino = {
        "global": rng.standard_normal((n_frames, 1536)).astype(np.float32),
        "hand": rng.standard_normal((n_frames, 768)).astype(np.float32),
        "present": np.ones((n_frames,), dtype=bool),
    }

    monkeypatch.setattr(prs, "check_required_files", lambda mode: None)
    monkeypatch.setattr(prs, "shared_config", lambda dirs: fake_config)
    monkeypatch.setattr(prs, "pendulum_frames", lambda video, work_dir: fake_frames)
    monkeypatch.setattr(prs.served, "window_times", lambda n: fake_times)

    def fake_branch(root, frames, work_dir, video_id, times, device, blend_weight, return_dino=False):
        return (fake_probs.copy(), fake_dino) if return_dino else fake_probs.copy()

    monkeypatch.setattr(prs, "branch_probabilities", fake_branch)

    # 1. Default off -> zero stepAlignment key
    p_off, _, _, info_off = prs.predict(tmp_path / "v.mp4", tmp_path, "round5", "cpu", step_alignment=False)
    assert "stepAlignment" not in info_off

    # 2. Enabled with real packaged bank -> identical probs + stepAlignment attached
    p_on, _, _, info_on = prs.predict(tmp_path / "v.mp4", tmp_path, "round5", "cpu", step_alignment=True)
    np.testing.assert_allclose(p_on, p_off, atol=1e-7)
    assert "stepAlignment" in info_on
    assert "length" in info_on["stepAlignment"]["steps"]

    # 3. Enabled with missing bank -> graceful skip, no error
    monkeypatch.setattr(sqa, "DEFAULT_EXEMPLAR_BANK", tmp_path / "nonexistent-bank.npz")
    p_miss, _, _, info_miss = prs.predict(tmp_path / "v.mp4", tmp_path, "round5", "cpu", step_alignment=True)
    np.testing.assert_allclose(p_miss, p_off, atol=1e-7)
    assert "stepAlignment" not in info_miss
