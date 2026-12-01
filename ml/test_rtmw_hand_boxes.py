"""Unit tests for ml/rtmw_hand_boxes.py and Phase 1 RTMW hand-box integration."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

import extract_hand_boxes as ehb
import pendulum_round5_serving as serving
import rtmw_hand_boxes as rhb


def _make_wholebody(num_people: int = 1) -> tuple[np.ndarray, np.ndarray]:
    kpts = np.zeros((num_people, 133, 2), dtype=np.float32)
    scores = np.zeros((num_people, 133), dtype=np.float32)
    return kpts, scores


def test_extract_hands_from_wholebody_filters_confidence_and_merges_people() -> None:
    kpts, scores = _make_wholebody(2)
    # Person 0 left hand: 4 valid points in [100..200, 50..150] on 1000x500 image
    kpts[0, 91:95] = [[100, 50], [150, 100], [200, 150], [120, 80]]
    scores[0, 91:95] = [0.8, 0.9, 0.7, 0.5]
    # Person 0 right hand: only 2 valid points -> must be ignored (<3)
    kpts[0, 112:114] = [[900, 450], [950, 480]]
    scores[0, 112:114] = [0.9, 0.9]
    # Person 1 right hand: 3 valid points in [400..500, 200..250]
    kpts[1, 112:115] = [[400, 200], [450, 225], [500, 250]]
    scores[1, 112:115] = [0.4, 0.6, 0.3]
    # One low-confidence outlier point (0.29 < 0.3) -> must be ignored
    kpts[1, 115] = [999, 499]
    scores[1, 115] = 0.29

    hands = rhb.extract_hands_from_wholebody(kpts, scores, width=1000, height=500)
    assert len(hands) == 2

    box = rhb.wholebody_to_union_box(kpts, scores, width=1000, height=500)
    assert box.dtype == np.float32
    assert box.shape == (4,)
    np.testing.assert_allclose(box, [0.1, 0.1, 0.5, 0.5], atol=1e-5)


def test_wholebody_to_union_box_returns_nan_when_no_valid_hands() -> None:
    empty_box = rhb.wholebody_to_union_box(np.zeros((0, 133, 2)), np.zeros((0, 133)), 640, 480)
    assert empty_box.dtype == np.float32
    assert np.all(np.isnan(empty_box))

    kpts, scores = _make_wholebody(1)
    kpts[0, 91:93] = [[100, 100], [120, 120]]
    scores[0, 91:93] = [0.9, 0.9]  # only 2 points < 3
    box = rhb.wholebody_to_union_box(kpts, scores, 640, 480)
    assert np.all(np.isnan(box))


def test_extract_boxes_from_frames_in_memory_and_search_every() -> None:
    calls = []

    def fake_model(img: np.ndarray):
        calls.append(img.shape)
        kpts, scores = _make_wholebody(1)
        kpts[0, 91:94] = [[20, 10], [40, 20], [60, 30]]
        scores[0, 91:94] = [0.9, 0.8, 0.7]
        return kpts, scores

    frames = [np.zeros((100, 200, 3), dtype=np.uint8) for _ in range(5)]
    boxes = rhb.extract_boxes_from_frames(frames, search_every=2, model=fake_model)

    assert len(calls) == 3  # indices 0, 2, 4
    assert boxes.shape == (5, 4)
    assert boxes.dtype == np.float32
    for idx in (0, 2, 4):
        np.testing.assert_allclose(boxes[idx], [0.1, 0.1, 0.3, 0.3], atol=1e-5)
    for idx in (1, 3):
        assert np.all(np.isnan(boxes[idx]))


def test_process_directory_contract_matches_extract_hand_boxes(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(4):
        cv2.imwrite(str(frames_dir / f"frame_{i:06d}.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))

    def fake_model(img: np.ndarray):
        kpts, scores = _make_wholebody(1)
        kpts[0, 112:116] = [[100, 50], [120, 60], [140, 70], [160, 80]]
        scores[0, 112:116] = [0.9, 0.9, 0.9, 0.9]
        return kpts, scores

    out_npy = tmp_path / "out" / "vid1.npy"
    out_npy.parent.mkdir()
    vid, found, searched = rhb.process(("vid1", str(frames_dir), str(out_npy)), model=fake_model)

    assert (vid, found, searched) == ("vid1", 2, 2)
    assert out_npy.is_file()
    assert not out_npy.with_suffix(".tmp.npy").exists()
    loaded = np.load(out_npy)
    assert loaded.shape == (4, 4)
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded[0], [0.5, 0.5, 0.8, 0.8], atol=1e-5)
    assert np.all(np.isnan(loaded[1]))


def test_get_wholebody_model_fails_loudly_when_weights_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="RTMW"):
        rhb.get_wholebody_model(
            det_model=tmp_path / "missing_det.onnx",
            pose_model=tmp_path / "missing_pose.onnx",
            device="cpu",
        )


def test_pendulum_serving_hand_boxes_rtmw_in_process_and_mediapipe_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame_paths = [tmp_path / f"frame_{i:06d}.jpg" for i in range(4)]
    monkeypatch.setattr(serving, "MEDIAPIPE_PYTHON", tmp_path / "missing_mp" / "python.exe")

    # Under LAB_HAND_BOX_BACKEND=rtmw, skips .venv-mediapipe completely
    monkeypatch.setenv("LAB_HAND_BOX_BACKEND", "rtmw")
    fake_raw = np.full((4, 4), np.nan, np.float32)
    fake_raw[0] = [0.2, 0.2, 0.4, 0.4]
    monkeypatch.setattr(rhb, "extract_boxes_from_paths", lambda paths: fake_raw)

    filled = serving.hand_boxes(frame_paths, tmp_path / "work", "clip")
    assert filled.shape == (4, 4)
    assert np.all(np.isfinite(filled))
    np.testing.assert_allclose(filled[1], [0.2, 0.2, 0.4, 0.4], atol=1e-5)

    # Switching back to mediapipe restores fail-loudly mediapipe path
    monkeypatch.setenv("LAB_HAND_BOX_BACKEND", "mediapipe")
    with pytest.raises(FileNotFoundError, match="mediapipe"):
        serving.hand_boxes(frame_paths, tmp_path / "work", "clip")


def test_extract_hand_boxes_cli_rtmw_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(2):
        cv2.imwrite(str(frames_dir / f"frame_{i:06d}.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))

    listing = tmp_path / "list.csv"
    with listing.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "frames_dir", "feature_frames"])
        w.writeheader()
        w.writerow({"video_id": "v0", "frames_dir": str(frames_dir), "feature_frames": 2})

    def fake_model(img: np.ndarray):
        kpts, scores = _make_wholebody(1)
        kpts[0, 91:94] = [[16, 16], [24, 24], [32, 32]]
        scores[0, 91:94] = [0.9, 0.9, 0.9]
        return kpts, scores

    monkeypatch.setattr(rhb, "get_wholebody_model", lambda: fake_model)
    out_dir = tmp_path / "boxes"
    monkeypatch.setattr(sys, "argv", ["extract_hand_boxes.py", "--list", str(listing), "--output", str(out_dir), "--backend", "rtmw"])
    ehb.main()

    arr = np.load(out_dir / "v0.npy")
    assert arr.shape == (2, 4)
    np.testing.assert_allclose(arr[0], [0.25, 0.25, 0.5, 0.5], atol=1e-5)
