"""Unit tests for ml/temporal_viterbi_eval.py (F1@tIoU, Edit Score, time-grounded steps, Viterbi)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from temporal_viterbi_eval import (
    edit_score,
    labels_to_segments,
    segment_f1_at_tiou,
    time_grounded_step_metrics,
    viterbi_protocol_decode,
)


def _sample_protocol() -> dict:
    return {
        "id": "demo_chem",
        "name": "Demo Chemistry",
        "steps": [
            {"id": "s1", "name": "Weigh", "acceptedLabels": ["weigh"], "after": []},
            {"id": "s2", "name": "Heat", "acceptedLabels": ["heat"], "after": ["s1"]},
            {"id": "s3", "name": "Filter", "acceptedLabels": ["filter"], "after": ["s2"]},
            {"id": "s4", "name": "Record", "acceptedLabels": [], "after": []},
        ],
    }


def test_segment_f1_at_tiou_exact_partial_and_one_to_one_greedy():
    gt = [
        {"label": "weigh", "start": 0.0, "end": 10.0},
        {"label": "heat", "start": 12.0, "end": 22.0},
    ]
    # First pred overlaps weigh with IoU = 4/10 = 0.40 (passes 0.10 & 0.25, fails 0.50)
    # Second pred is a duplicate on the same weigh segment (must NOT double-count as TP)
    # Third pred matches heat exactly (IoU = 1.0)
    pred = [
        {"label": "weigh", "start": 0.0, "end": 4.0},
        {"label": "weigh", "start": 5.0, "end": 9.0},
        {"label": "heat", "start": 12.0, "end": 22.0},
    ]
    res = segment_f1_at_tiou(pred, gt, thresholds=(0.10, 0.25, 0.50))

    assert res[0.10]["tp"] == 2 and res[0.10]["fp"] == 1 and res[0.10]["fn"] == 0
    assert res[0.25]["tp"] == 2 and res[0.25]["fp"] == 1 and res[0.25]["fn"] == 0
    assert res[0.50]["tp"] == 1 and res[0.50]["fp"] == 2 and res[0.50]["fn"] == 1
    assert res[0.25]["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 0))
    assert res[0.50]["f1"] == pytest.approx(2 * 1 / (2 * 1 + 2 + 1))


def test_edit_score_collapses_consecutive_duplicates_and_measures_order():
    gt = [
        {"label": "weigh", "start": 0.0, "end": 5.0},
        {"label": "heat", "start": 6.0, "end": 10.0},
        {"label": "filter", "start": 11.0, "end": 15.0},
    ]
    # Consecutive duplicate "heat" should collapse to [weigh, heat, filter] -> 1.0
    pred_dup = [
        {"label": "weigh", "start": 0.0, "end": 4.0},
        {"label": "heat", "start": 5.0, "end": 7.0},
        {"label": "heat", "start": 8.0, "end": 10.0},
        {"label": "filter", "start": 11.0, "end": 15.0},
    ]
    assert edit_score(pred_dup, gt) == pytest.approx(1.0)

    # Reversed order [filter, heat, weigh] has Levenshtein distance 2 over length 3 -> 1/3
    pred_rev = [
        {"label": "filter", "start": 0.0, "end": 5.0},
        {"label": "heat", "start": 6.0, "end": 10.0},
        {"label": "weigh", "start": 11.0, "end": 15.0},
    ]
    assert edit_score(pred_rev, gt) == pytest.approx(1.0 - 2.0 / 3.0)


def test_time_grounded_step_metrics_rejects_wrong_time_predictions():
    protocol = _sample_protocol()
    gt = [
        {"label": "weigh", "start": 0.0, "end": 6.0},
        {"label": "heat", "start": 10.0, "end": 18.0},
        # filter is absent in GT (truth=False)
    ]
    # weigh is predicted at the RIGHT time (0..5s)
    # heat is predicted at the WRONG time (40..46s -> >=1s so legacy counts it as HIT, grounded must NOT!)
    # filter is absent in pred (reject)
    pred = [
        {"label": "weigh", "start": 0.0, "end": 5.0},
        {"label": "heat", "start": 40.0, "end": 46.0},
    ]
    metrics = time_grounded_step_metrics(pred, gt, protocol, min_tiou=0.20, min_overlap_s=1.0)

    assert metrics["total_steps"] == 3  # s4 has empty acceptedLabels -> excluded
    # Legacy: weigh=hit, heat=hit (wrong time!), filter=reject -> 3/3 = 100%
    assert metrics["legacy"]["hit"] == 2
    assert metrics["legacy"]["reject"] == 1
    assert metrics["legacy"]["agreement"] == pytest.approx(1.0)

    # Grounded: weigh=hit, heat=wrong_time (not hit!), filter=reject -> 2/3
    assert metrics["grounded"]["hit"] == 1
    assert metrics["grounded"]["wrong_time_hits"] == 1
    assert metrics["grounded"]["agreement"] == pytest.approx(2.0 / 3.0)
    assert metrics["grounded"]["recall"] == pytest.approx(0.5)
    assert metrics["grounded"]["precision"] == pytest.approx(0.5)

    heat_row = next(r for r in metrics["steps"] if r["step_id"] == "s2")
    assert heat_row["legacy_detected"] is True
    assert heat_row["grounded_hit"] is False
    assert heat_row["wrong_time"] is True


def test_viterbi_suppresses_isolated_fragment_with_stay_bonus():
    protocol = _sample_protocol()
    actions = ["background", "weigh", "heat", "filter"]
    # 12 windows at 0.5s stride (6.0s total): strong "weigh" with a 1-window noisy "heat" spike at t=5
    times = np.arange(1, 13, dtype=np.float64) * 0.5
    probs = np.full((12, 4), 0.02, dtype=np.float64)
    probs[:, 1] = 0.94  # weigh
    # Single-window spike where heat is slightly higher than weigh
    probs[5] = [0.05, 0.35, 0.58, 0.02]

    # Without stay_bonus, frame 5 flips to heat
    _, states_no_stay = viterbi_protocol_decode(
        probs, times, actions, protocol, stay_bonus=0.0, order_penalty=0.0, min_segment_seconds=0.5, return_states=True
    )
    assert states_no_stay[5] == 2  # heat

    # With stay_bonus=1.5, the isolated 1-window spike is suppressed cleanly
    obs, states_stay = viterbi_protocol_decode(
        probs, times, actions, protocol, stay_bonus=1.5, order_penalty=0.0, min_segment_seconds=1.0, return_states=True
    )
    assert np.all(states_stay == 1)
    assert len(obs) == 1
    assert obs[0]["label"] == "weigh"
    assert obs[0]["start"] == pytest.approx(0.0)
    assert obs[0]["end"] == pytest.approx(6.0)


def test_viterbi_penalizes_reverse_order_jump_after_dependency():
    protocol = _sample_protocol()
    actions = ["background", "weigh", "heat", "filter"]
    # Sequence: 4 windows of clear "heat", then 4 windows where "weigh" (prerequisite of heat!)
    # is only slightly preferred over "heat" (0.52 vs 0.44).
    times = np.arange(1, 9, dtype=np.float64) * 0.5
    probs = np.zeros((8, 4), dtype=np.float64)
    probs[:4] = [0.02, 0.02, 0.94, 0.02]  # clear heat
    probs[4:] = [0.02, 0.52, 0.44, 0.02]  # slight edge to weigh (reverse jump: heat -> weigh)

    # With order_penalty=0.0 (and stay_bonus=0.0), decoder jumps backward to weigh
    _, states_no_pen = viterbi_protocol_decode(
        probs, times, actions, protocol, stay_bonus=0.0, order_penalty=0.0, min_segment_seconds=1.0, return_states=True
    )
    assert list(states_no_pen[4:]) == [1, 1, 1, 1]

    # With order_penalty=1.5 (even with stay_bonus=0.0), direct reverse jump heat -> weigh is penalized
    # enough that staying in heat wins over jumping back to its prerequisite weigh.
    obs_pen, states_pen = viterbi_protocol_decode(
        probs, times, actions, protocol, stay_bonus=0.0, order_penalty=1.5, min_segment_seconds=1.0, return_states=True
    )
    assert np.all(states_pen == 2)
    assert len(obs_pen) == 1 and obs_pen[0]["label"] == "heat"


def test_labels_to_segments_ignores_background_and_respects_gaps():
    actions = ["background", "weigh", "heat"]
    times = np.array([0.5, 1.0, 1.5, 2.0, 5.0, 5.5], dtype=np.float64)
    labels = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)
    segs = labels_to_segments(labels, times, actions)
    assert segs == [
        {"label": "weigh", "start": 0.5, "end": 1.5},
        {"label": "weigh", "start": 4.5, "end": 5.5},
    ]


def test_viterbi_background_bias_suppresses_low_margin_foreground():
    protocol = _sample_protocol()
    actions = ["background", "weigh", "heat", "filter"]
    times = np.arange(1, 9, dtype=np.float64) * 0.5
    # Low-margin foreground: weigh=0.56 vs background=0.40
    probs = np.tile(np.array([[0.40, 0.56, 0.02, 0.02]], dtype=np.float64), (len(times), 1))

    obs_zero, states_zero = viterbi_protocol_decode(
        probs, times, actions, protocol,
        stay_bonus=1.0, order_penalty=1.0, background_bias=0.0, minimum_confidence=0.0,
        min_segment_seconds=1.0, return_states=True,
    )
    assert np.all(states_zero == 1)
    assert len(obs_zero) == 1 and obs_zero[0]["label"] == "weigh"

    # Raising background_bias=0.75 lifts log(0.40)+0.75 > log(0.56), keeping decoder in background
    obs_biased, states_biased = viterbi_protocol_decode(
        probs, times, actions, protocol,
        stay_bonus=1.0, order_penalty=1.0, background_bias=0.75, minimum_confidence=0.0,
        min_segment_seconds=1.0, return_states=True,
    )
    assert np.all(states_biased == 0)
    assert obs_biased == []


def test_viterbi_minimum_confidence_filters_low_confidence_segments():
    protocol = _sample_protocol()
    actions = ["background", "weigh", "heat", "filter"]
    times = np.arange(1, 13, dtype=np.float64) * 0.5
    probs = np.zeros((12, 4), dtype=np.float64)
    # First 6 windows (3.0s): low-confidence weigh (0.38 wins over bg=0.32, heat=0.15, filter=0.15)
    probs[:6] = [0.32, 0.38, 0.15, 0.15]
    # Last 6 windows (3.0s): high-confidence heat (0.88)
    probs[6:] = [0.04, 0.04, 0.88, 0.04]

    obs_unfiltered = viterbi_protocol_decode(
        probs, times, actions, protocol,
        stay_bonus=1.0, order_penalty=1.0, background_bias=0.0, minimum_confidence=0.0,
        min_segment_seconds=1.0,
    )
    assert [o["label"] for o in obs_unfiltered] == ["weigh", "heat"]

    obs_filtered = viterbi_protocol_decode(
        probs, times, actions, protocol,
        stay_bonus=1.0, order_penalty=1.0, background_bias=0.0, minimum_confidence=0.45,
        min_segment_seconds=1.0,
    )
    assert len(obs_filtered) == 1
    assert obs_filtered[0]["label"] == "heat"
    assert obs_filtered[0]["id"] == "action-1"
    assert obs_filtered[0]["confidence"] == pytest.approx(0.88, abs=1e-4)
