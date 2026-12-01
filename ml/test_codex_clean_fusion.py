"""Sanity checks for paired grouping statistics; no model inference."""
import numpy as np
import pytest
from codex_evaluate_clean_fusion import cluster_statistics


def test_identical_predictions_have_zero_effect_and_p_one():
    y = np.asarray([0, 1, 0, 1])
    prediction = np.asarray([0, 0, 1, 1])
    groups = np.asarray(["a", "a", "b", "b"])
    result = cluster_statistics(y, prediction, prediction, groups, 2, draws=100, permutations=100)
    assert result["groups"] == 2
    assert result["micro_ci95"] == [0, 0]
    assert result["macro_ci95"] == [0, 0]
    assert result["micro_permutation_p"] == result["macro_permutation_p"] == 1


def test_perfect_improvement_and_grouping_unit_are_preserved():
    y = np.tile(np.array([0, 1]), 12)
    groups = np.repeat(np.array(["a", "b", "c", "d"]), 6)
    result = cluster_statistics(y, 1 - y, y, groups, 2, draws=100, permutations=100)
    assert result["groups"] == 4
    assert result["micro_delta"] == result["macro_delta"] == 1
    assert result["micro_ci95"] == result["macro_ci95"] == [1, 1]


def test_empty_or_misaligned_pairs_are_rejected():
    with pytest.raises(ValueError):
        cluster_statistics(np.array([]), np.array([]), np.array([]), np.array([]), 2)
    with pytest.raises(ValueError):
        cluster_statistics(np.array([0]), np.array([0]), np.array([0]), np.array([]), 2)
