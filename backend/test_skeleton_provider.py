"""Unit tests for backend/skeleton_provider.py and Phase 3 multi-person behavior features."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

import emotion_safety as es
import skeleton_provider as sp


def _make_person(cx: float, cy: float, scale: float = 100.0, with_hands: bool = True) -> tuple[np.ndarray, np.ndarray]:
    kpts = np.zeros((133, 2), dtype=np.float32)
    scores = np.zeros((133,), dtype=np.float32)
    # Body 0..16 around (cx, cy)
    offsets = {
        0: (0.0, -0.5),   # nose
        1: (-0.1, -0.55), # left_eye
        2: (0.1, -0.55),  # right_eye
        3: (-0.2, -0.5),  # left_ear
        4: (0.2, -0.5),   # right_ear
        5: (-0.3, -0.2),  # left_shoulder
        6: (0.3, -0.2),   # right_shoulder
        7: (-0.45, 0.0),  # left_elbow
        8: (0.45, 0.0),   # right_elbow
        9: (-0.5, 0.2),   # left_wrist
        10: (0.5, 0.2),   # right_wrist
        11: (-0.2, 0.3),  # left_hip
        12: (0.2, 0.3),   # right_hip
        13: (-0.2, 0.6),  # left_knee
        14: (0.2, 0.6),   # right_knee
        15: (-0.2, 0.9),  # left_ankle
        16: (0.2, 0.9),   # right_ankle
    }
    for idx, (dx, dy) in offsets.items():
        kpts[idx] = [cx + dx * scale, cy + dy * scale]
        scores[idx] = 0.9
    if with_hands:
        for i in range(21):
            kpts[91 + i] = [cx - 0.5 * scale + i * 0.5, cy + 0.2 * scale + i * 0.5]
            scores[91 + i] = 0.85
            kpts[112 + i] = [cx + 0.5 * scale + i * 0.5, cy + 0.2 * scale + i * 0.5]
            scores[112 + i] = 0.85
    return kpts, scores


def test_wholebody_to_skeleton_ranks_primary_first_and_maps_names() -> None:
    p_small_k, p_small_s = _make_person(200, 200, scale=40.0, with_hands=False)
    p_large_k, p_large_s = _make_person(500, 300, scale=150.0, with_hands=True)
    kpts = np.stack([p_small_k, p_large_k])
    scores = np.stack([p_small_s, p_large_s])

    result, lms_list = sp.wholebody_to_skeleton(kpts, scores, width=1000, height=600)
    assert len(result["poses"]) == 2
    assert result["pose"] == result["poses"][0]
    # Primary operator (index 0) must be the larger person centered at x=0.5
    assert abs(result["pose"]["nose"]["x"] - 0.5) < 0.01
    assert abs(result["poses"][1]["nose"]["x"] - 0.2) < 0.01
    # Hands extracted for the person with hands
    assert len(result["hands"]) == 2
    sides = {h["side"] for h in result["hands"]}
    assert sides == {"Left", "Right"}
    for h in result["hands"]:
        assert "wrist" in h["landmarks"]
        assert len(h["landmarks"]) == 21

    # 33-point landmarks compatible with emotion_safety.extract_posture_features
    assert len(lms_list) == 2
    assert len(lms_list[0]) == 33
    posture_feats = es.extract_posture_features(lms_list[0])
    assert posture_feats.shape == (69,)
    assert np.all(np.isfinite(posture_feats))


def test_rtmw_provider_detect_and_has_hands() -> None:
    p_k, p_s = _make_person(320, 240, scale=100.0, with_hands=True)
    provider = sp.RTMWProvider(model=lambda img: (p_k[None, ...], p_s[None, ...]))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    det = provider.detect(frame)
    assert det["pose"] is not None
    assert len(det["poses"]) == 1
    assert len(det["hands"]) == 2
    assert provider.has_hands(frame) is True
    assert len(provider.detect_pose_landmarks(frame)) == 1

    # Empty frame -> no hands, pose None
    empty_provider = sp.RTMWProvider(model=lambda img: (np.zeros((0, 133, 2)), np.zeros((0, 133))))
    det_empty = empty_provider.detect(frame)
    assert det_empty == {"pose": None, "poses": [], "hands": []}
    assert empty_provider.has_hands(frame) is False


def test_mediapipe_provider_backward_compatible() -> None:
    fake_pose = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.9) for _ in range(33)]
    fake_hand = [SimpleNamespace(x=0.4, y=0.6, z=0.0) for _ in range(21)]

    fake_pose_lm = SimpleNamespace(detect=lambda img: SimpleNamespace(pose_landmarks=[fake_pose, fake_pose]))
    fake_hand_lm = SimpleNamespace(
        detect=lambda img: SimpleNamespace(
            hand_landmarks=[fake_hand],
            handedness=[[SimpleNamespace(category_name="Right")]],
        )
    )

    provider = sp.MediaPipeProvider(pose_lm=fake_pose_lm, hand_lm=fake_hand_lm)
    # Bypass MPImage creation so test runs in .venv-vla without mediapipe installed
    provider._to_mp_image = lambda frame_bgr: frame_bgr  # type: ignore[method-assign]

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    det = provider.detect(frame)
    assert det["pose"] is not None
    assert len(det["poses"]) == 2
    assert len(det["hands"]) == 1
    assert det["hands"][0]["side"] == "Right"
    assert provider.has_hands(frame) is True
    assert len(provider.detect_pose_landmarks(frame)) == 2


def test_get_skeleton_provider_validation_and_missing_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Unsupported skeleton backend"):
        sp.get_skeleton_provider("unknown_backend")

    monkeypatch.setenv("LAB_SKELETON_BACKEND", "rtmw")
    with pytest.raises(FileNotFoundError, match="RTMW"):
        sp.get_skeleton_provider(det_model=tmp_path / "no_det.onnx", pose_model=tmp_path / "no_pose.onnx")


def _make_mp_landmarks(cx: float, cy: float) -> list[sp.Landmark]:
    lms = [sp.Landmark(x=cx, y=cy, z=0.0, visibility=0.95) for _ in range(33)]
    lms[11] = sp.Landmark(x=cx - 0.05, y=cy - 0.1, z=0.0, visibility=0.95)
    lms[12] = sp.Landmark(x=cx + 0.05, y=cy - 0.1, z=0.0, visibility=0.95)
    lms[23] = sp.Landmark(x=cx - 0.04, y=cy + 0.1, z=0.0, visibility=0.95)
    lms[24] = sp.Landmark(x=cx + 0.04, y=cy + 0.1, z=0.0, visibility=0.95)
    return lms


def test_emotion_safety_multi_person_behavior_features(monkeypatch: pytest.MonkeyPatch) -> None:
    # 4 frames where person A stays at x=0.2 and person B approaches from x=0.8 -> 0.65 -> 0.50 -> 0.35
    xs_b = [0.80, 0.65, 0.50, 0.35]
    pose_history = [_make_mp_landmarks(0.20, 0.50) for _ in xs_b]
    poses_history = [[_make_mp_landmarks(0.20, 0.50), _make_mp_landmarks(xb, 0.50)] for xb in xs_b]

    # Default mediapipe: hardcoded single-person values preserved
    monkeypatch.delenv("LAB_POSTURE_BACKEND", raising=False)
    feats_mp = es.extract_behavior_features(pose_history, poses_history=poses_history)
    assert feats_mp.shape == (15,)
    assert feats_mp[0] == pytest.approx(1.0)
    assert feats_mp[1] == pytest.approx(1.0)
    assert feats_mp[2] == pytest.approx(2.2)
    assert feats_mp[3] == pytest.approx(0.0)

    # RTMW enabled: real multi-person geometry populated
    monkeypatch.setenv("LAB_POSTURE_BACKEND", "rtmw")
    feats_rtmw = es.extract_behavior_features(pose_history, poses_history=poses_history)
    assert feats_rtmw.shape == (15,)
    assert feats_rtmw[0] == pytest.approx(2.0)        # person_count_mean
    assert feats_rtmw[1] == pytest.approx(2.0)        # person_count_max
    assert feats_rtmw[2] == pytest.approx(0.15, abs=1e-4)  # min pair distance (0.35 - 0.20)
    assert feats_rtmw[3] == pytest.approx(0.15, abs=1e-4)  # pair approach speed per frame
    # Non-pair features remain identical
    np.testing.assert_allclose(feats_rtmw[4:], feats_mp[4:], atol=1e-5)


def test_mp33_to_coco17_and_build_sequence_shapes() -> None:
    assert len(es.MP33_TO_COCO17) == 17
    assert es.MP33_TO_COCO17[0] == 0    # nose
    assert es.MP33_TO_COCO17[5] == 11   # left_shoulder
    assert es.MP33_TO_COCO17[16] == 28  # right_ankle

    # Single-person 12-frame Landmark list
    pose_history = [_make_mp_landmarks(0.30 + 0.01 * t, 0.50) for t in range(12)]
    seq_single = es.build_coco17_sequence(pose_history)
    assert seq_single.shape == (1, 2, 12, 17, 3)
    assert seq_single.dtype == np.float32
    assert np.all(seq_single[0, 1] == 0.0)  # second person zero-padded
    assert seq_single[0, 0, 0, 5, 0] == pytest.approx(0.25, abs=1e-5)  # left_shoulder x

    # Multi-person 6-frame history -> padded to 12 frames with both persons populated
    poses_history = [
        [_make_mp_landmarks(0.25, 0.50), _make_mp_landmarks(0.75, 0.50)]
        for _ in range(6)
    ]
    seq_multi = es.build_coco17_sequence(pose_history[:6], poses_history=poses_history)
    assert seq_multi.shape == (1, 2, 12, 17, 3)
    assert seq_multi[0, 0, 11, 5, 0] == pytest.approx(0.20, abs=1e-5)
    assert seq_multi[0, 1, 11, 5, 0] == pytest.approx(0.70, abs=1e-5)


def test_stgcnpp_onnx_inference_and_mode_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    onnx_path = es.MODEL_BASE / "danger" / "behavior" / "stgcnpp-behavior.onnx"
    if not onnx_path.exists():
        pytest.skip(f"ST-GCN++ ONNX weight not present in clean checkout: {onnx_path}")

    pose_history = [_make_mp_landmarks(0.45, 0.50) for _ in range(12)]
    poses_history = [[_make_mp_landmarks(0.45, 0.50)] for _ in range(12)]
    valid_kinds = {"normal", "fight", "push", "fall", "run"}

    # Direct STGCNPPBehavior ONNX inference
    model = es.STGCNPPBehavior()
    kind, conf, label, summary = model.predict(pose_history, poses_history=poses_history)
    assert kind in valid_kinds
    assert 0.0 <= conf <= 1.0
    assert isinstance(label, str) and len(label) > 0
    assert isinstance(summary, str)

    # Default mode = mlp (zero regression)
    monkeypatch.delenv("LAB_BEHAVIOR_MODEL", raising=False)
    k_mlp, c_mlp, l_mlp, s_mlp = es.predict_behavior(pose_history, poses_history=poses_history)
    assert k_mlp in valid_kinds
    assert 0.0 <= c_mlp <= 1.0
    assert isinstance(l_mlp, str) and isinstance(s_mlp, str)

    # Env switch to stgcnpp
    monkeypatch.setenv("LAB_BEHAVIOR_MODEL", "stgcnpp")
    k_gcn, c_gcn, l_gcn, s_gcn = es.predict_behavior(pose_history, poses_history=poses_history)
    assert k_gcn in valid_kinds
    assert 0.0 <= c_gcn <= 1.0
    assert isinstance(l_gcn, str) and isinstance(s_gcn, str)

    # Explicit override & invalid mode check
    k_ov, _, _, _ = es.predict_behavior(pose_history, model_mode="mlp")
    assert k_ov == k_mlp
    with pytest.raises(ValueError, match="Unsupported LAB_BEHAVIOR_MODEL"):
        es.predict_behavior(pose_history, model_mode="invalid_mode")
