"""Unit tests for the CV post-processing selection logic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv_postprocess as cv
import predict_universal_video as served

PROTOCOLS = {"mechanics", "redox", "titration", "microscope", "dna", "alum_preparation", "chromatography",
             "planaria_cutting", "electricity", "parallelogram"}


def trial(params: cv.PostParams, agree: int, accuracy: float = 0.5, macro: float = 0.3) -> dict:
    return {"params": params, "step_agree": agree, "window_accuracy": accuracy, "window_macro": macro}


def test_current_matches_served_constants() -> None:
    # CURRENT 必须镜像服务端实读常数（现由 postprocess_defaults 提供），测试里不抄具体数值。
    assert cv.CURRENT == cv.PostParams(served.SMOOTHING_WINDOWS, 0.0,
                                       served.MINIMUM_CONFIDENCE, served.MINIMUM_SEGMENT_SECONDS)
    assert cv.CURRENT in cv.grid()
    assert len(cv.grid()) == 6 * 6 * 4 * 4


def test_background_bias_is_new_array_and_shifts_background() -> None:
    p = np.array([[0.4, 0.6], [0.5, 0.5]])
    out = cv.apply_background_bias(p, np.log(2.0))
    assert np.allclose(out.sum(1), 1.0)
    assert np.allclose(out[0], [0.8 / 1.4, 0.6 / 1.4])
    assert np.allclose(p, [[0.4, 0.6], [0.5, 0.5]])
    assert cv.apply_background_bias(p, 0.0) is not p


def test_smooth_matches_served_smooth() -> None:
    p = np.random.default_rng(0).random((37, 4))
    assert np.allclose(cv.smooth_windows(p, served.SMOOTHING_WINDOWS), served.smooth(p))
    assert np.allclose(cv.smooth_windows(p, 1), p)


def test_windows_for_stride_keeps_time_span_and_is_odd() -> None:
    assert cv.windows_for_stride(5, 0.5) == 5
    assert cv.windows_for_stride(5, 0.1) == 25
    assert cv.windows_for_stride(4, 0.1) == 21
    assert cv.windows_for_stride(1, 0.1) == 1


def test_served_constants_patch_and_restore_even_on_error() -> None:
    before = (served.SMOOTHING_WINDOWS, served.MINIMUM_CONFIDENCE, served.MINIMUM_SEGMENT_SECONDS)
    with pytest.raises(RuntimeError):
        with cv.served_constants(cv.PostParams(9, 0.0, 0.3, 1.0)):
            assert (served.SMOOTHING_WINDOWS, served.MINIMUM_CONFIDENCE, served.MINIMUM_SEGMENT_SECONDS) == (9, 0.3, 1.0)
            raise RuntimeError
    assert (served.SMOOTHING_WINDOWS, served.MINIMUM_CONFIDENCE, served.MINIMUM_SEGMENT_SECONDS) == before


def test_select_prefers_more_steps_within_window_constraint() -> None:
    better = cv.PostParams(9, 0.0, 0.5, 2.0)
    too_costly = cv.PostParams(13, 0.0, 0.5, 2.0)
    trials = [trial(cv.CURRENT, 10), trial(better, 13, accuracy=0.495), trial(too_costly, 20, accuracy=0.48)]
    chosen, reason = cv.select(trials, cv.CURRENT)
    assert chosen["params"] == better and reason == "selected"


def test_select_rejects_macro_recall_drop() -> None:
    trials = [trial(cv.CURRENT, 10), trial(cv.PostParams(9, 0.0, 0.5, 2.0), 15, macro=0.28)]
    chosen, reason = cv.select(trials, cv.CURRENT)
    assert chosen["params"] == cv.CURRENT and reason == "kept_current_gain_below_threshold"


def test_select_keeps_current_when_gain_small() -> None:
    trials = [trial(cv.CURRENT, 10), trial(cv.PostParams(9, 0.0, 0.5, 2.0), 11)]
    chosen, reason = cv.select(trials, cv.CURRENT)
    assert chosen["params"] == cv.CURRENT and reason.startswith("kept")


def test_select_tie_breaks_by_macro_then_fewer_changes() -> None:
    one_change = cv.PostParams(9, 0.0, 0.5, 2.0)
    two_changes = cv.PostParams(9, 0.25, 0.5, 2.0)
    chosen, _ = cv.select([trial(cv.CURRENT, 10), trial(two_changes, 14), trial(one_change, 14)], cv.CURRENT)
    assert chosen["params"] == one_change
    chosen, _ = cv.select([trial(cv.CURRENT, 10), trial(two_changes, 14, macro=0.31), trial(one_change, 14)], cv.CURRENT)
    assert chosen["params"] == two_changes


def test_select_requires_baseline() -> None:
    with pytest.raises(ValueError):
        cv.select([trial(cv.PostParams(9, 0.0, 0.5, 2.0), 3)], cv.CURRENT)


def test_experiment_for_maps_only_unambiguous_folders() -> None:
    root = "D:\\p\\datasets"
    assert cv.experiment_for("x", f"{root}\\simple-pendulum\\x\\frames_5fps", PROTOCOLS) == "mechanics"
    assert cv.experiment_for("BV1", f"{root}\\public-20261031\\redox\\BV1\\frames_5fps", PROTOCOLS) == "redox"
    assert cv.experiment_for("BV1", f"{root}\\public-20261031\\unknown\\BV1\\frames_5fps", PROTOCOLS) is None
    assert cv.experiment_for("titration-BV1", f"{root}\\u\\datasets\\titration-BV1\\frames_5fps", PROTOCOLS) == "titration"
    assert cv.experiment_for("refraction-BV1", f"{root}\\u\\datasets\\refraction-BV1\\frames_5fps", PROTOCOLS) is None
    assert cv.experiment_for("bio-01", f"{root}\\project-action-20261026\\bio-01\\frames_5fps", PROTOCOLS) is None
    assert cv.experiment_for("alum-04", f"{root}\\alum\\alum-04\\frames_5fps", PROTOCOLS) == "alum_preparation"


def test_apply_corrections_returns_copy() -> None:
    ids = np.array(["a", "a", "a", "b"])
    times = np.array([1.0, 2.0, 3.0, 2.0])
    truth = np.array([1, 1, 1, 1])
    fixed = cv.apply_corrections(ids, times, truth, [{"video": "a", "start": 1.5, "end": 3.0, "to": "bg"}], ["bg", "x"])
    assert fixed.tolist() == [1, 0, 1, 1]
    assert truth.tolist() == [1, 1, 1, 1]


def test_selection_hash_is_stable() -> None:
    assert cv.selection_hash({"b": 1, "a": 2}) == cv.selection_hash({"a": 2, "b": 1})
