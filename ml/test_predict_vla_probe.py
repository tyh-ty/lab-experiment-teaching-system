"""Unlabelled timeline inference must preserve causality and never emit grades."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import predict_vla_probe as predictor
import pytest
import torch
from safetensors.torch import save_file
from vla_probe_data import ACTION_IDS, LABELS, digest
from vla_probe_model import TemporalHead


@pytest.fixture
def fixture_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    video = tmp_path / "unlabelled.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    assert writer.isOpened()
    for index in range(40):
        writer.write(np.full((24, 32, 3), index * 5, dtype=np.uint8))
    writer.release()
    # Deliberately invalid annotations must never be opened by video inference.
    (tmp_path / "action_segments.csv").write_text(
        "invalid annotations", encoding="utf-8"
    )
    head_dir = tmp_path / "head"
    head_dir.mkdir()
    head = TemporalHead(4, 6, hidden_size=2)
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.zero_()
        head.classifier[-1].bias[1] = 10
    save_file(head.state_dict(), str(head_dir / "head.safetensors"))
    np.savez(head_dir / "normalization.npz", mean=np.zeros(4), std=np.ones(4))
    protocol = {"schema": "test-frozen-protocol", "trainable_backbone_parameters": 0}
    config = {
        "schemaVersion": 1,
        "labels": LABELS,
        "action_ids": ACTION_IDS,
        "feature_size": 4,
        "frames_per_clip": 3,
        "hidden_size": 2,
        "window_seconds": 1.2,
        "protocol": protocol,
        "head_sha256": digest(head_dir / "head.safetensors"),
        "normalization_sha256": digest(head_dir / "normalization.npz"),
        "minimum_confidence": 0.75,
        "minimum_margin": 0.15,
    }
    (head_dir / "head-config.json").write_text(json.dumps(config), encoding="utf-8")
    rubric_dir = tmp_path / "backend/models/actions/mechanics"
    rubric_dir.mkdir(parents=True)
    rubric = {
        "id": "test",
        "steps": [
            {
                "id": "length",
                "name": "Measure length",
                "actions": ["measure_length"],
                "points": 100,
            }
        ],
    }
    (rubric_dir / "action-config.json").write_text(
        json.dumps({"rubric": rubric}), encoding="utf-8"
    )
    calls = []

    class FakeBackbone:
        def __init__(self, cache_dir: Path, *, device: str, offline: bool):
            assert device == "cpu"
            self.protocol = protocol

        def encode(self, paths: list[Path]) -> np.ndarray:
            calls.extend(paths)
            return np.zeros((len(paths), 4), dtype=np.float32)

    monkeypatch.setattr(predictor, "FrozenSmolVLABackbone", FakeBackbone)
    return {
        "root": tmp_path,
        "video": video,
        "head_dir": head_dir,
        "protocol": protocol,
        "calls": calls,
    }


def test_unlabelled_video_has_causal_timestamps_and_no_grade(fixture_run: dict) -> None:
    run = fixture_run
    output = run["root"] / "timeline"
    result = predictor.predict_video(
        run["video"],
        run["head_dir"],
        output,
        root=run["root"],
        device="cpu",
        offline=True,
        batch_size=6,
    )
    predictions = result["predictions"]
    assert [p["time"] for p in predictions] == pytest.approx(np.arange(1.2, 4.0, 0.2))
    assert all(p["accepted"] and p["actionId"] == "measure_length" for p in predictions)
    assert all(max(p["frame_times"]) <= p["time"] for p in predictions)
    assert predictions[0]["frame_times"] == pytest.approx([0.2, 0.6, 1.2])
    assert len(result["actionSegments"]) == 1
    assert result["steps"][0]["status"] == "candidate"
    assert result["steps"][0]["score"] is None
    assert result["steps"][0]["maxScore"] is None
    assert result["scoring_enabled"] is False
    assert result["requiresReview"] is True
    assert result["overallScore"] is None
    assert result["operator_id"] is None
    assert "uncalibrated" in " ".join(result["limitations"])
    assert (output / "timeline.json").is_file()
    with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(predictions)


def test_content_cache_reuses_features_across_output_directories(
    fixture_run: dict,
) -> None:
    run = fixture_run
    for index in range(2):
        predictor.predict_video(
            run["video"],
            run["head_dir"],
            run["root"] / f"out{index}",
            root=run["root"],
            device="cpu",
            offline=True,
        )
        if index == 0:
            first_calls = len(run["calls"])
    assert first_calls > 0
    assert len(run["calls"]) == first_calls


@pytest.mark.parametrize("filename", ["head.safetensors", "normalization.npz"])
def test_head_artifact_hash_change_is_rejected(
    fixture_run: dict, filename: str
) -> None:
    run = fixture_run
    (run["head_dir"] / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        predictor.load_head(run["head_dir"], run["protocol"])


def test_backbone_protocol_must_match_exactly(fixture_run: dict) -> None:
    run = fixture_run
    with pytest.raises(ValueError, match="protocol"):
        predictor.load_head(run["head_dir"], {**run["protocol"], "different": True})


def test_low_margin_rejects_prediction_and_breaks_segments(fixture_run: dict) -> None:
    run = fixture_run
    path = run["head_dir"] / "head-config.json"
    config = json.loads(path.read_text())
    config["minimum_margin"] = 1
    path.write_text(json.dumps(config), encoding="utf-8")
    result = predictor.predict_video(
        run["video"],
        run["head_dir"],
        run["root"] / "rejected",
        root=run["root"],
        device="cpu",
    )
    assert all(not prediction["accepted"] for prediction in result["predictions"])
    assert result["actionSegments"] == []
    assert result["steps"][0]["status"] == "unconfirmed"
    assert result["steps"][0]["score"] is None


def test_zero_standard_deviation_rejected_even_with_matching_hash(
    fixture_run: dict,
) -> None:
    run = fixture_run
    normalization = run["head_dir"] / "normalization.npz"
    np.savez(normalization, mean=np.zeros(4), std=np.zeros(4))
    path = run["head_dir"] / "head-config.json"
    config = json.loads(path.read_text())
    config["normalization_sha256"] = digest(normalization)
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="normalization"):
        predictor.load_head(run["head_dir"], run["protocol"])


def test_video_shorter_than_warmup_fails(fixture_run: dict) -> None:
    run = fixture_run
    short = run["root"] / "short.avi"
    writer = cv2.VideoWriter(str(short), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="short"):
        predictor.predict_video(
            short,
            run["head_dir"],
            run["root"] / "short-output",
            root=run["root"],
            device="cpu",
        )


def test_nonzero_decoder_pts_is_normalized_before_causal_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ShiftedCapture:
        def __init__(self, path: str):
            self.index = 0

        def isOpened(self) -> bool:
            return True

        def get(self, key: int) -> float:
            return 10.0 if key == cv2.CAP_PROP_FPS else self.index * 100.0

        def read(self) -> tuple[bool, np.ndarray | None]:
            self.index += 1
            if self.index > 20:
                return False, None
            return True, np.zeros((24, 32, 3), np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(predictor.cv2, "VideoCapture", ShiftedCapture)
    frames, metadata = predictor.sample_video(
        tmp_path / "shifted.avi", tmp_path / "frames"
    )
    assert frames[0].time == frames[0].source_time == 0
    assert metadata["source_start_pts_seconds"] == pytest.approx(0.1)
    assert all(frame.source_time <= frame.time + 1e-8 for frame in frames)
