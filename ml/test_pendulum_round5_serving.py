"""Unit tests for serving the round-5 pendulum refit and its background-removed fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pendulum_round5_serving as serving
import predict_universal_video as served


# ---------------------------------------------------------------- mode selection

def test_mode_defaults_to_fusion_when_unset_or_blank() -> None:
    assert serving.pendulum_mode(None) == "fusion"
    assert serving.pendulum_mode("  ") == "fusion"


@pytest.mark.parametrize("value, expected", [("fusion", "fusion"), ("ROUND5", "round5"), (" legacy ", "legacy")])
def test_mode_accepts_known_values_case_insensitively(value: str, expected: str) -> None:
    assert serving.pendulum_mode(value) == expected


def test_mode_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="pendulum model"):
        serving.pendulum_mode("round6")


# ---------------------------------------------------------------- fusion

def test_fuse_weights_the_masked_branch_by_alpha() -> None:
    original = np.array([[0.8, 0.2], [0.4, 0.6]])
    masked = np.array([[0.0, 1.0], [1.0, 0.0]])
    fused = serving.fuse(original, masked, 0.25)
    np.testing.assert_allclose(fused, 0.75 * original + 0.25 * masked)
    assert fused is not original


def test_fuse_with_zero_alpha_returns_a_copy_of_the_original() -> None:
    original = np.array([[0.8, 0.2]])
    fused = serving.fuse(original, np.array([[0.0, 1.0]]), 0.0)
    np.testing.assert_array_equal(fused, original)
    fused[0, 0] = 0.0
    assert original[0, 0] == 0.8


def test_fuse_rejects_misaligned_branches() -> None:
    with pytest.raises(ValueError, match="aligned"):
        serving.fuse(np.ones((3, 2)), np.ones((2, 2)), 0.25)


@pytest.mark.parametrize("alpha", [-0.1, 1.5, float("nan")])
def test_fuse_rejects_alpha_outside_unit_interval(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        serving.fuse(np.ones((1, 2)), np.ones((1, 2)), alpha)


# ---------------------------------------------------------------- packaged config

def write_config(directory: Path, **overrides) -> Path:
    directory.mkdir(parents=True)
    payload = {"kind": "universal-refit", "actions": ["background", "measure_length"], "arms": ["rgb", "dino", "dinohand"],
               "blendWeight": 0.58,
               "postprocess": {"fusion": 1.0, "temperature": 0.7, "weak_bias": 0.0, "smoothing_windows": 1,
                               "minimum_confidence": 0.4, "minimum_segment_seconds": 2.0}}
    payload.update(overrides)
    (directory / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def test_read_config_returns_blend_weight_temperature_and_post_params(tmp_path: Path) -> None:
    config = serving.read_config(write_config(tmp_path / "set1"))
    assert config.blend_weight == 0.58
    assert config.temperature == 0.7
    assert (config.smoothing_windows, config.minimum_confidence, config.minimum_segment_seconds) == (1, 0.4, 2.0)
    assert config.actions == ["background", "measure_length"]


def test_read_config_rejects_configs_that_mix_in_online_probabilities(tmp_path: Path) -> None:
    directory = write_config(tmp_path / "set1", postprocess={"fusion": 0.5, "temperature": 0.7, "weak_bias": 0.0,
                                                             "smoothing_windows": 1, "minimum_confidence": 0.4,
                                                             "minimum_segment_seconds": 2.0})
    with pytest.raises(ValueError, match="fusion"):
        serving.read_config(directory)


def test_read_config_rejects_weak_bias(tmp_path: Path) -> None:
    directory = write_config(tmp_path / "set1", postprocess={"fusion": 1.0, "temperature": 0.7, "weak_bias": 0.5,
                                                             "smoothing_windows": 1, "minimum_confidence": 0.4,
                                                             "minimum_segment_seconds": 2.0})
    with pytest.raises(ValueError, match="weak_bias"):
        serving.read_config(directory)


def test_shared_config_requires_every_set_to_agree(tmp_path: Path) -> None:
    first = write_config(tmp_path / "set1")
    second = write_config(tmp_path / "set2", blendWeight=0.5)
    with pytest.raises(ValueError, match="differ"):
        serving.shared_config([first, second])


# ---------------------------------------------------------------- refit probabilities

class Fixed(torch.nn.Module):
    """Member whose logits ignore the input."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.logits = torch.tensor(logits)

    def forward(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return self.logits.expand(len(x), -1)


def member(logits: list[float], width: int) -> tuple:
    return Fixed(logits), np.zeros(width, np.float32), np.ones(width, np.float32)


def test_refit_probabilities_blends_rgb_with_the_mean_of_both_dino_arms() -> None:
    frames, times = 20, served.window_times(20)
    rgb = np.random.default_rng(0).normal(size=(frames, 8)).astype(np.float32)
    dino = {"global": np.zeros((frames, 6), np.float32), "hand": np.zeros((frames, 4), np.float32),
            "present": np.ones(frames, bool)}
    ensemble = {"rgb": [member([0.0, 0.0], 24)], "dino": [member([np.log(3.0), 0.0], 18)],
                "dinohand": [member([0.0, np.log(3.0)], 13)]}
    p = serving.refit_probabilities(ensemble, rgb, dino, times, torch.device("cpu"), blend_weight=0.58)
    # rgb: 0.5/0.5; dino: 0.75/0.25; dinohand: 0.25/0.75 -> dino mean 0.5/0.5
    np.testing.assert_allclose(p, np.full((len(times), 2), 0.5), atol=1e-6)


def test_refit_probabilities_rejects_misaligned_dino_features() -> None:
    times = served.window_times(20)
    dino = {"global": np.zeros((19, 6), np.float32), "hand": np.zeros((19, 4), np.float32), "present": np.ones(19, bool)}
    ensemble = {"rgb": [member([0.0, 0.0], 24)], "dino": [member([0.0, 0.0], 18)], "dinohand": [member([0.0, 0.0], 13)]}
    with pytest.raises(ValueError, match="aligned"):
        serving.refit_probabilities(ensemble, np.zeros((20, 8), np.float32), dino, times, torch.device("cpu"), 0.58)


# ---------------------------------------------------------------- observations

def test_observations_use_the_round5_post_processing_not_the_served_defaults() -> None:
    actions = ["background", "measure_length", "measure_diameter"]
    times = served.window_times(5 * 12)
    p = np.tile([0.1, 0.45, 0.45], (len(times), 1))
    p[:, 1] += 0.01
    p[:, 2] -= 0.01
    config = serving.RefitConfig(actions=actions, blend_weight=0.58, temperature=1.0, smoothing_windows=1,
                                 minimum_confidence=0.4, minimum_segment_seconds=2.0)
    rows = serving.observations(p, times, config, ["measure_length", "measure_diameter"])
    assert [r["label"] for r in rows] == ["measure_length"]
    # module constants are untouched afterwards
    assert served.MINIMUM_CONFIDENCE == served.POSTPROCESS_DEFAULTS.minimum_confidence
    assert served.SMOOTHING_WINDOWS == served.POSTPROCESS_DEFAULTS.smoothing_windows


# ---------------------------------------------------------------- background mask

class Boxes(SimpleNamespace):
    pass


def seg_result(polygons: list[np.ndarray], classes: list[int]):
    masks = SimpleNamespace(xy=polygons) if polygons else None
    return SimpleNamespace(masks=masks, boxes=Boxes(cls=torch.tensor(classes)))


def apparatus_result(boxes: list[list[float]], classes: list[int], names: dict[int, str]):
    return SimpleNamespace(names=names, boxes=Boxes(xyxy=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                                    cls=torch.tensor(classes)))


def test_keep_mask_keeps_people_and_small_tools_but_not_large_boxes() -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    person = np.array([[10, 10], [40, 10], [40, 60], [10, 60]], np.float32)
    table = np.array([[100, 50], [190, 50], [190, 90], [100, 90]], np.float32)
    seg = seg_result([person, table], [0, 60])  # 60 = COCO dining table, not kept
    names = {0: "caliper", 1: "ruler", 2: "pendulum"}
    apparatus = apparatus_result([[150, 5, 160, 15], [60, 0, 200, 100], [120, 20, 130, 30]], [0, 1, 2], names)
    mask = serving.keep_mask(image, seg, apparatus, np.ones((1, 1), np.uint8))
    assert mask[30, 20] == 255  # person
    assert mask[70, 150] == 0  # table
    assert mask[10, 155] == 255  # small caliper box
    assert mask[50, 80] == 0  # ruler box larger than 2% of the frame
    assert mask[25, 125] == 0  # pendulum class is not kept


def test_grey_out_replaces_everything_outside_the_mask() -> None:
    image = np.full((4, 4, 3), 200, np.uint8)
    mask = np.zeros((4, 4), np.uint8)
    mask[1:3, 1:3] = 255
    out = serving.grey_out(image, mask)
    assert tuple(out[0, 0]) == serving.GREY
    assert tuple(out[1, 1]) == (200, 200, 200)
    assert image[0, 0, 0] == 200


# ---------------------------------------------------------------- frames like the training set

def test_training_size_scales_to_480_px_height_with_even_width() -> None:
    assert serving.training_size(1080, 1920) == (854, 480)
    assert serving.training_size(544, 960) == (848, 480)
    assert serving.training_size(480, 854) == (854, 480)


def fake_video(tmp_path: Path, name: str = "clip.mp4", payload: bytes = b"video") -> Path:
    video = tmp_path / name
    video.write_bytes(payload)
    return video


def test_frames_are_written_once_and_reused_for_the_same_video(tmp_path: Path, monkeypatch) -> None:
    frames = [np.full((1080, 1920, 3), i, np.uint8) for i in range(3)]
    calls = []

    def sampler(video):
        calls.append(video)
        yield from frames

    monkeypatch.setattr(served, "iter_timestamped_rgb_frames", sampler)
    video = fake_video(tmp_path)
    first = serving.pendulum_frames(video, tmp_path / "work")
    second = serving.pendulum_frames(video, tmp_path / "work")
    assert len(first) == 3 and first == second and len(calls) == 1
    import cv2
    assert cv2.imread(str(first[0])).shape == (480, 854, 3)


def test_frames_are_rebuilt_when_the_video_changes(tmp_path: Path, monkeypatch) -> None:
    lengths = iter([3, 2])

    def sampler(video):
        yield from [np.zeros((480, 854, 3), np.uint8)] * next(lengths)

    monkeypatch.setattr(served, "iter_timestamped_rgb_frames", sampler)
    video = fake_video(tmp_path)
    assert len(serving.pendulum_frames(video, tmp_path / "work")) == 3
    video.write_bytes(b"another longer video")
    assert len(serving.pendulum_frames(video, tmp_path / "work")) == 2


def test_frames_are_rebuilt_when_a_frame_went_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(served, "iter_timestamped_rgb_frames",
                        lambda video: iter([np.zeros((480, 854, 3), np.uint8)] * 3))
    video = fake_video(tmp_path)
    paths = serving.pendulum_frames(video, tmp_path / "work")
    paths[1].unlink()
    assert len(serving.pendulum_frames(video, tmp_path / "work")) == 3


# ---------------------------------------------------------------- fail loudly

def test_hand_boxes_refuse_to_run_without_mediapipe(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LAB_HAND_BOX_BACKEND", "mediapipe")
    monkeypatch.setattr(serving, "MEDIAPIPE_PYTHON", tmp_path / "missing" / "python.exe")
    with pytest.raises(FileNotFoundError, match="mediapipe"):
        serving.hand_boxes([tmp_path / "frame_000000.jpg"], tmp_path, "clip")


def test_required_files_are_checked_before_any_work(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(serving, "MASKED_DIR", tmp_path / "masked")
    monkeypatch.setattr(serving, "SEG_WEIGHTS", tmp_path / "masked" / "yolov8s-seg.pt")
    with pytest.raises(FileNotFoundError, match="masked"):
        serving.check_required_files("fusion")
    serving.check_required_files("round5")  # the round-5 package itself is installed

@pytest.mark.parametrize("limit", [1, 1 << 20])
def test_buffer_replays_training_jpegs_in_order_and_at_detector_stride(tmp_path, limit):
    import cv2
    from tempfile import SpooledTemporaryFile

    rng = np.random.default_rng(42)
    expected = []
    with SpooledTemporaryFile(max_size=limit, dir=tmp_path) as stream:
        buffer = serving._FrameBuffer(stream)
        for _ in range(5):
            image = rng.integers(0, 256, (72, 108, 3), dtype=np.uint8)
            buffer.append(image, serving.FRAME_JPEG_QUALITY)
            path = tmp_path / "reference.jpg"
            assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, serving.FRAME_JPEG_QUALITY])
            expected.append(cv2.imread(str(path)))
        np.testing.assert_array_equal(list(buffer.images(2)), expected[::2])
        np.testing.assert_array_equal(list(buffer.images()), expected)
