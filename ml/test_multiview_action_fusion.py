"""Tests for multi-camera and multi-view action recognition fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from codex_multiview_eval import evaluate as codex_evaluate
from multiview_action_fusion import (
    CameraStream,
    FusionConfig,
    align_camera_probabilities,
    compute_camera_weights,
    evaluate_clean_oof_multiview,
    fuse_camera_streams,
    fuse_intra_camera_views,
    run_multiview_fusion,
)
from multiview_action_fusion import (
    main as fusion_main,
)


def test_align_camera_probabilities_respects_time_offset() -> None:
    canonical_times = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    cam2_times = np.array([2.0, 3.0, 4.0], dtype=np.float64)
    cam2_probs = np.array(
        [
            [0.8, 0.2],
            [0.1, 0.9],
            [0.3, 0.7],
        ],
        dtype=np.float64,
    )

    aligned, valid_mask = align_camera_probabilities(
        cam_times=cam2_times,
        cam_probs=cam2_probs,
        canonical_times=canonical_times,
        offset_seconds=1.0,
    )

    assert valid_mask.tolist() == [True, True, True]
    np.testing.assert_allclose(aligned, cam2_probs, atol=1e-6)


def test_align_camera_probabilities_marks_out_of_range_invalid() -> None:
    canonical_times = np.array([0.0, 1.0, 5.0], dtype=np.float64)
    cam_times = np.array([1.0, 2.0], dtype=np.float64)
    cam_probs = np.array([[0.2, 0.8], [0.7, 0.3]], dtype=np.float64)

    aligned, valid_mask = align_camera_probabilities(
        cam_times=cam_times,
        cam_probs=cam_probs,
        canonical_times=canonical_times,
        offset_seconds=0.0,
        max_gap_seconds=0.6,
    )

    assert valid_mask.tolist() == [False, True, False]
    np.testing.assert_allclose(aligned[1], [0.2, 0.8], atol=1e-6)


def test_fuse_camera_streams_default_canonical_times_subtracts_primary_offset() -> None:
    classes = ["background", "measure_length"]
    primary = CameraStream(
        camera_id="cam_primary",
        times=np.array([2.0, 3.0], dtype=np.float64),
        probabilities=np.array([[0.1, 0.9], [0.2, 0.8]], dtype=np.float64),
        offset_seconds=1.0,
        is_primary=True,
    )
    secondary = CameraStream(
        camera_id="cam_secondary",
        times=np.array([1.0, 2.0], dtype=np.float64),
        probabilities=np.array([[0.15, 0.85], [0.25, 0.75]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=False,
    )

    result = fuse_camera_streams(streams=[primary, secondary], classes=classes, canonical_times=None)

    np.testing.assert_allclose(result["canonical_times"], [1.0, 2.0], atol=1e-6)
    assert result["baseline_labels"] == ["measure_length", "measure_length"]
    assert result["candidate_labels"] == ["measure_length", "measure_length"]


def test_fuse_camera_streams_rejects_timestamps_when_cameras_out_of_range() -> None:
    classes = ["background", "measure_length"]
    # Both cameras only cover [1.0, 2.0]; canonical_times includes t=50.0 (all invalid)
    # and t=3.0 where only secondary camera is valid.
    primary = CameraStream(
        camera_id="cam_primary",
        times=np.array([1.0, 2.0], dtype=np.float64),
        probabilities=np.array([[0.05, 0.95], [0.05, 0.95]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=True,
    )
    secondary = CameraStream(
        camera_id="cam_secondary",
        times=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        probabilities=np.array([[0.05, 0.95], [0.05, 0.95], [0.05, 0.95]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=False,
    )

    result = fuse_camera_streams(
        streams=[primary, secondary],
        classes=classes,
        canonical_times=np.array([1.0, 3.0, 50.0], dtype=np.float64),
        config=FusionConfig(smoothing_windows=1, min_confidence=0.40, min_margin=0.05),
    )

    # At t=1.0 both valid; at t=3.0 primary invalid -> baseline unknown, candidate valid;
    # at t=50.0 all cameras invalid -> both baseline and candidate must be unknown & unaccepted.
    assert result["baseline_labels"] == ["measure_length", "unknown", "unknown"]
    assert result["baseline_accepted"] == [True, False, False]
    assert result["candidate_labels"] == ["measure_length", "measure_length", "unknown"]
    assert result["candidate_accepted"] == [True, True, False]



def test_default_canonical_times_subtracts_primary_offset() -> None:
    classes = ["background", "measure_length"]
    # Primary camera started 2.0s after canonical t=0 (local times 3.0, 4.0 correspond to canonical 1.0, 2.0)
    cam_primary = CameraStream(
        camera_id="cam_primary",
        times=np.array([3.0, 4.0], dtype=np.float64),
        probabilities=np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64),
        offset_seconds=2.0,
        is_primary=True,
    )
    # Secondary camera has offset 0.0 and local times [1.0, 2.0]
    cam_secondary = CameraStream(
        camera_id="cam_sec",
        times=np.array([1.0, 2.0], dtype=np.float64),
        probabilities=np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=False,
    )

    result = fuse_camera_streams(
        streams=[cam_primary, cam_secondary],
        classes=classes,
        canonical_times=None,
        config=FusionConfig(smoothing_windows=1, max_gap_seconds=0.2),
    )

    np.testing.assert_allclose(result["canonical_times"], [1.0, 2.0], atol=1e-6)
    assert result["baseline_labels"] == ["measure_length", "background"]
    assert result["candidate_labels"] == ["measure_length", "background"]


def test_invalid_camera_coverage_forces_unknown_and_unaccepted() -> None:
    classes = ["background", "measure_length"]
    canonical_times = np.array([1.0, 5.0, 10.0], dtype=np.float64)
    # Primary camera only covers t=1.0; Secondary camera covers t=1.0 and t=5.0; neither covers t=10.0
    cam_primary = CameraStream(
        camera_id="cam_primary",
        times=np.array([1.0, 1.5], dtype=np.float64),
        probabilities=np.array([[0.05, 0.95], [0.05, 0.95]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=True,
    )
    cam_secondary = CameraStream(
        camera_id="cam_sec",
        times=np.array([1.0, 5.0], dtype=np.float64),
        probabilities=np.array([[0.05, 0.95], [0.05, 0.95]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=False,
    )

    result = fuse_camera_streams(
        streams=[cam_primary, cam_secondary],
        classes=classes,
        canonical_times=canonical_times,
        config=FusionConfig(smoothing_windows=1, max_gap_seconds=0.6),
    )

    # At t=5.0, primary camera is out-of-range so baseline must be unknown/unaccepted,
    # while candidate succeeds via secondary camera.
    assert result["baseline_labels"] == ["measure_length", "unknown", "unknown"]
    assert result["baseline_accepted"] == [True, False, False]
    # At t=10.0, ALL cameras are out-of-range so candidate must also be unknown/unaccepted.
    assert result["candidate_labels"] == ["measure_length", "measure_length", "unknown"]
    assert result["candidate_accepted"] == [True, True, False]


def test_compute_camera_weights_prefers_sharp_foreground_over_occluded_view() -> None:
    p_cam0 = np.array(
        [
            [0.42, 0.30, 0.28],
            [0.45, 0.28, 0.27],
        ],
        dtype=np.float64,
    )
    p_cam1 = np.array(
        [
            [0.05, 0.90, 0.05],
            [0.04, 0.92, 0.04],
        ],
        dtype=np.float64,
    )
    probs_stack = np.stack([p_cam0, p_cam1], axis=0)
    valid_mask = np.ones((2, 2), dtype=bool)
    hand_present = np.array([[0.1, 0.1], [0.95, 0.95]], dtype=np.float64)

    weights = compute_camera_weights(
        probs_stack=probs_stack,
        valid_mask=valid_mask,
        hand_presence=hand_present,
        background_index=0,
        config=FusionConfig(),
    )

    assert weights.shape == (2, 2)
    np.testing.assert_allclose(weights.sum(axis=0), [1.0, 1.0], atol=1e-6)
    assert np.all(weights[1] > weights[0])
    assert np.all(weights[1] > 0.65)


def test_fuse_intra_camera_views_downweights_missing_hand_stream() -> None:
    p_v3 = np.array([[0.10, 0.80, 0.10]], dtype=np.float64)
    p_dino_global = np.array([[0.08, 0.84, 0.08]], dtype=np.float64)
    p_dino_hand = np.array([[0.70, 0.15, 0.15]], dtype=np.float64)
    hand_ratio = np.array([0.0], dtype=np.float64)

    fused = fuse_intra_camera_views(
        p_v3=p_v3,
        p_dino_global=p_dino_global,
        p_dino_hand=p_dino_hand,
        hand_presence_ratio=hand_ratio,
    )

    assert fused.shape == (1, 3)
    assert int(fused[0].argmax()) == 1
    assert fused[0, 1] > 0.70


def test_fuse_camera_streams_recovers_occluded_actions_and_never_uses_truth() -> None:
    classes = ["background", "measure_length", "release_timing"]
    times = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5], dtype=np.float64)
    p_front = np.array(
        [
            [0.45, 0.30, 0.25],
            [0.44, 0.31, 0.25],
            [0.46, 0.29, 0.25],
            [0.10, 0.10, 0.80],
            [0.08, 0.10, 0.82],
            [0.09, 0.09, 0.82],
        ],
        dtype=np.float64,
    )
    p_side = np.array(
        [
            [0.05, 0.88, 0.07],
            [0.06, 0.87, 0.07],
            [0.05, 0.89, 0.06],
            [0.42, 0.30, 0.28],
            [0.43, 0.29, 0.28],
            [0.41, 0.30, 0.29],
        ],
        dtype=np.float64,
    )
    streams = [
        CameraStream(
            camera_id="cam_front",
            times=times,
            probabilities=p_front,
            offset_seconds=0.0,
            is_primary=True,
            hand_presence=np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9]),
        ),
        CameraStream(
            camera_id="cam_side",
            times=times,
            probabilities=p_side,
            offset_seconds=0.0,
            is_primary=False,
            hand_presence=np.array([0.95, 0.95, 0.95, 0.1, 0.1, 0.1]),
        ),
    ]

    result = fuse_camera_streams(
        streams=streams,
        classes=classes,
        canonical_times=times,
        config=FusionConfig(smoothing_windows=1, min_confidence=0.45, min_margin=0.10),
    )

    expected_truth = [
        "measure_length",
        "measure_length",
        "measure_length",
        "release_timing",
        "release_timing",
        "release_timing",
    ]
    baseline_hits = sum(b == t for b, t in zip(result["baseline_labels"], expected_truth))
    candidate_hits = sum(c == t for c, t in zip(result["candidate_labels"], expected_truth))
    assert baseline_hits == 3
    assert candidate_hits == 6
    assert all(result["candidate_accepted"])


def test_fuse_camera_streams_rejects_out_of_range_timestamps_as_unknown() -> None:
    classes = ["background", "measure_length"]
    # Primary covers [1.0, 2.0], secondary covers [1.0, 2.0, 10.0], neither covers 50.0
    primary = CameraStream(
        camera_id="cam_primary",
        times=np.array([1.0, 2.0], dtype=np.float64),
        probabilities=np.array([[0.05, 0.95], [0.05, 0.95]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=True,
    )
    secondary = CameraStream(
        camera_id="cam_secondary",
        times=np.array([1.0, 2.0, 10.0], dtype=np.float64),
        probabilities=np.array([[0.05, 0.95], [0.05, 0.95], [0.04, 0.96]], dtype=np.float64),
        offset_seconds=0.0,
        is_primary=False,
    )
    canonical = np.array([1.0, 2.0, 10.0, 50.0], dtype=np.float64)
    result = fuse_camera_streams(
        streams=[primary, secondary],
        classes=classes,
        canonical_times=canonical,
        config=FusionConfig(smoothing_windows=1),
    )
    # At t=10.0, primary is out of range (baseline must reject as unknown), secondary is valid
    assert result["baseline_labels"][2] == "unknown"
    assert result["baseline_accepted"][2] is False
    assert result["candidate_labels"][2] == "measure_length"
    assert result["candidate_accepted"][2] is True

    # At t=50.0, ALL cameras are out of range -> both baseline and candidate must be unknown & unaccepted
    assert result["baseline_labels"][3] == "unknown"
    assert result["baseline_accepted"][3] is False
    assert result["candidate_labels"][3] == "unknown"
    assert result["candidate_accepted"][3] is False



def test_run_multiview_fusion_produces_codex_compatible_predictions(tmp_path: Path) -> None:
    classes = ["background", "drip_titrate", "observe_result"]
    manifest = {
        "schema": "real-multiview-manifest-v1",
        "label_status": "AI 弱标注",
        "classes": classes,
        "recordings": [
            {
                "recording_id": "rec_titration_01",
                "source_id": "src_titration_01",
                "experiment": "titration",
                "view_mode": "synced_multicam",
                "split": "test",
                "timestamps": [1.0, 1.5, 2.0, 2.5],
                "truth": ["drip_titrate", "drip_titrate", "observe_result", None],
                "event_ids": ["ev_drip", "ev_drip", "ev_obs", "ev_unlabeled"],
                "cameras": [
                    {
                        "camera_id": "cam_main",
                        "is_primary": True,
                        "offset_seconds": 0.0,
                        "timestamps": [1.0, 1.5, 2.0, 2.5],
                        "probabilities": [
                            [0.45, 0.30, 0.25],
                            [0.44, 0.31, 0.25],
                            [0.10, 0.15, 0.75],
                            [0.34, 0.33, 0.33],
                        ],
                    },
                    {
                        "camera_id": "cam_closeup",
                        "is_primary": False,
                        "offset_seconds": 0.0,
                        "timestamps": [1.0, 1.5, 2.0, 2.5],
                        "probabilities": [
                            [0.05, 0.88, 0.07],
                            [0.06, 0.86, 0.08],
                            [0.08, 0.12, 0.80],
                            [0.34, 0.33, 0.33],
                        ],
                    },
                ],
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    out_dir = tmp_path / "out"

    summary = run_multiview_fusion(manifest_path=manifest_path, output_dir=out_dir)

    pred_path = out_dir / "predictions.json"
    summary_path = out_dir / "eval_summary.json"
    obs_path = out_dir / "observations.json"
    assert pred_path.is_file()
    assert summary_path.is_file()
    assert obs_path.is_file()

    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    codex_report = codex_evaluate(payload)

    assert codex_report["test"]["labeled_rows"] == 3
    assert codex_report["test"]["unlabeled_rows"] == 1
    assert codex_report["test"]["candidate"]["accuracy"] > codex_report["test"]["baseline"]["accuracy"]
    assert summary["test"]["candidate"]["accuracy"] == codex_report["test"]["candidate"]["accuracy"]


def test_run_multiview_fusion_supports_flat_videos_manifest_and_npz(tmp_path: Path) -> None:
    classes = ["background", "measure_length"]
    npz_path = tmp_path / "cam_ruler.npz"
    np.savez_compressed(
        npz_path,
        times=np.array([1.0, 1.5], dtype=np.float64),
        p_v3=np.array([[0.05, 0.95], [0.06, 0.94]], dtype=np.float64),
        p_dino=np.array([[0.04, 0.96], [0.05, 0.95]], dtype=np.float64),
        p_dinohand=np.array([[0.08, 0.92], [0.07, 0.93]], dtype=np.float64),
        hand_present=np.array([1.0, 1.0], dtype=np.float64),
    )
    manifest = {
        "classes": classes,
        "label_status": "AI 弱标注",
        "videos": [
            {
                "recording_id": "pendulum_multicam_01",
                "source_id": "src_pendulum_01",
                "camera_id": "cam_wide",
                "is_primary": True,
                "offset": 0.0,
                "split": "test",
                "timestamps": [1.0, 1.5],
                "probabilities": [[0.60, 0.40], [0.58, 0.42]],
                "segments": [{"start": 0.8, "end": 1.8, "label": "measure_length", "event_id": "step_len"}],
            },
            {
                "recording_id": "pendulum_multicam_01",
                "source_id": "src_pendulum_01",
                "camera_id": "cam_ruler",
                "is_primary": False,
                "offset": 0.0,
                "split": "test",
                "npz_path": "cam_ruler.npz",
                "segments": [{"start": 0.8, "end": 1.8, "label": "measure_length", "event_id": "step_len"}],
            },
        ],
    }
    m_path = tmp_path / "flat_manifest.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    out_dir = tmp_path / "flat_out"

    summary = run_multiview_fusion(manifest_path=m_path, output_dir=out_dir)

    assert summary["test"]["independent_recordings"] == 1
    assert summary["test"]["baseline"]["accuracy"] == 0.0
    assert summary["test"]["candidate"]["accuracy"] == 1.0


def test_evaluate_clean_oof_multiview_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    oof_path = tmp_path / "synthetic_oof.npz"
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    np.savez_compressed(
        feat_dir / "vid_1.npz",
        present=np.ones(30, dtype=bool),
    )
    np.savez_compressed(
        oof_path,
        rgb=np.array([[0.60, 0.40], [0.55, 0.45], [0.20, 0.80]], dtype=np.float32),
        dino=np.array([[0.15, 0.85], [0.10, 0.90], [0.10, 0.90]], dtype=np.float32),
        dinohand=np.array([[0.20, 0.80], [0.15, 0.85], [0.15, 0.85]], dtype=np.float32),
        fused=np.array([[0.52, 0.48], [0.25, 0.75], [0.15, 0.85]], dtype=np.float32),
        video=np.array(["vid_1", "vid_1", "vid_1"]),
        truth=np.array([1, 1, 1], dtype=np.int64),
        time=np.array([1.2, 1.7, 2.2], dtype=np.float64),
        fold=np.array([0, 0, 0], dtype=np.int64),
        actions=np.array(["background", "measure_length"]),
        content_cluster=np.array(["cluster_1", "cluster_1", "cluster_1"]),
        primary=np.array([True, True, True]),
    )
    out_dir = tmp_path / "oof_out"
    report = evaluate_clean_oof_multiview(output_dir=out_dir, oof_npz_path=oof_path, features_dir=feat_dir)
    assert report["clean_oof_comparison"]["multiview_gated_smoothed_accuracy"] == 1.0
    assert report["clean_oof_comparison"]["unsmoothed_fusion_058_accuracy"] < 1.0

    # Verify CLI --manifest entrypoint
    manifest = {
        "classes": ["background", "measure_length"],
        "recordings": [
            {
                "recording_id": "r1",
                "source_id": "s1",
                "split": "test",
                "timestamps": [1.0],
                "truth": ["measure_length"],
                "cameras": [
                    {
                        "camera_id": "c1",
                        "timestamps": [1.0],
                        "probabilities": [[0.1, 0.9]],
                    }
                ],
            }
        ],
    }
    m_path = tmp_path / "cli_manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")
    cli_out = tmp_path / "cli_out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["multiview_action_fusion", "--manifest", str(m_path), "--output-dir", str(cli_out)],
    )
    fusion_main()
    assert (cli_out / "predictions.json").is_file()
