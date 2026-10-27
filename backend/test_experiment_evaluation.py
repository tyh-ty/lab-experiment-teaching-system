"""Experiment-specific evidence and teacher grading, independent of ML assets."""

import copy
import importlib
import math

import pytest


def api():
    return importlib.import_module("experiment_evaluation")


def observation(label="weighing", start=2, end=5, identifier="o1"):
    return {
        "id": identifier,
        "label": label,
        "start": start,
        "end": end,
        "confidence": 0.9,
        "source": "action-context-candidate",
    }


def test_named_protocols_have_stable_steps_and_a_hundred_points():
    module = api()
    for identifier in (
        "alum_preparation",
        "hydra_acid",
        "hydra_anesthesia",
        "planaria_cutting",
        "chromatography",
    ):
        protocol = module.build_protocol(identifier)
        assert protocol["id"] == identifier
        assert sum(step["maxScore"] for step in protocol["steps"]) == 100
        assert len({step["id"] for step in protocol["steps"]}) == len(protocol["steps"])
        assert all(step["qualityChecks"] for step in protocol["steps"])
        assert protocol["rubricStatus"] == "draft_requires_teacher_confirmation"


def test_one_observed_action_is_evidence_only_and_never_a_completed_experiment():
    module = api()
    protocol = module.build_protocol("alum_preparation")
    result = module.evaluate_experiment(protocol, [observation()])
    row = next(row for row in result["steps"] if "weighing" in row["acceptedLabels"])
    assert row["status"] == "observed_candidate"
    assert row["evidence"][0]["start"] == 2
    assert row["score"] is None
    assert result["overallScore"] is None
    assert result["pendingPoints"] == 100
    assert result["reviewedPoints"] == 0
    assert result["requiresReview"] is True


def test_the_same_observation_does_not_complete_an_unrelated_experiment():
    module = api()
    result = module.evaluate_experiment(
        module.build_protocol("hydra_acid"), [observation()]
    )
    assert not any(row["evidence"] for row in result["steps"])
    assert result["unexpectedObservations"][0]["label"] == "weighing"
    assert all(row["score"] is None for row in result["steps"])


def test_absence_and_unknown_are_review_states_not_zero_or_missing():
    module = api()
    result = module.evaluate_experiment(
        module.build_protocol("alum_preparation"), [observation("unknown")]
    )
    assert all(
        row["status"] in {"unobserved", "manual_review"} for row in result["steps"]
    )
    assert all(row["score"] is None for row in result["steps"])
    assert not result["unexpectedObservations"]


def test_order_check_uses_video_times_instead_of_reordering_evidence_to_fit_steps():
    module = api()
    protocol = module.build_protocol("hydra_acid")
    result = module.evaluate_experiment(
        protocol,
        [
            observation("microscope", 1, 4, "early"),
            observation("pipette", 8, 12, "late"),
        ],
    )
    assert result["orderWarnings"]
    microscope = next(
        row for row in result["steps"] if "microscope" in row["acceptedLabels"]
    )
    assert microscope["evidence"][0]["start"] == 1
    assert microscope["score"] is None


def test_custom_and_unsupported_experiments_preserve_their_actual_steps():
    module = api()
    names = ["连接电路", "读取电压"]
    protocol = module.build_protocol(
        "electricity", experiment_name="电路连接与测量", steps=names
    )
    assert [row["name"] for row in protocol["steps"]] == names
    assert protocol["inferenceSupported"] is False
    result = module.evaluate_experiment(protocol, [observation("liquid_stirring")])
    assert all(row["status"] == "manual_review" for row in result["steps"])
    assert result["overallScore"] is None


def test_teacher_can_assign_step_scores_and_only_a_complete_review_has_a_total():
    module = api()
    base = module.evaluate_experiment(module.build_protocol("alum_preparation"), [])
    original = copy.deepcopy(base)
    first = base["steps"][0]
    partial = module.apply_teacher_review(
        base, [{"stepId": first["id"], "score": 0, "comment": "复核视频后确认未完成"}]
    )
    assert partial["steps"][0]["status"] == "reviewed"
    assert partial["steps"][0]["score"] == 0
    assert partial["overallScore"] is None
    assert partial["pendingPoints"] == 100 - first["maxScore"]
    reviews = [
        {"stepId": row["id"], "score": row["maxScore"], "comment": "视频复核"}
        for row in base["steps"]
    ]
    reviewed = module.apply_teacher_review(partial, reviews)
    assert reviewed["overallScore"] == 100
    assert reviewed["pendingPoints"] == 0
    assert reviewed["requiresReview"] is False
    assert base == original
    cleared = module.apply_teacher_review(
        reviewed,
        [{"stepId": first["id"], "score": None, "comment": "镜头未覆盖，撤回判断"}],
    )
    assert cleared["overallScore"] is None
    assert cleared["steps"][0]["status"] == "unobserved"


@pytest.mark.parametrize("score", [-1, 1000, 10**400, math.nan, math.inf, True, "5"])
def test_invalid_teacher_points_are_rejected(score):
    module = api()
    result = module.evaluate_experiment(module.build_protocol("hydra_acid"), [])
    with pytest.raises(ValueError):
        module.apply_teacher_review(
            result, [{"stepId": result["steps"][0]["id"], "score": score}]
        )


def test_unknown_and_duplicate_review_steps_are_rejected():
    module = api()
    result = module.evaluate_experiment(module.build_protocol("alum_preparation"), [])
    with pytest.raises(ValueError):
        module.apply_teacher_review(result, [{"stepId": "made-up", "score": 0}])
    review = {"stepId": result["steps"][0]["id"], "score": 0}
    with pytest.raises(ValueError):
        module.apply_teacher_review(result, [review, review])


@pytest.mark.parametrize(
    "change", [{"end": 1}, {"start": -1}, {"confidence": math.nan}, {"confidence": 2}]
)
def test_invalid_model_evidence_is_rejected(change):
    module = api()
    with pytest.raises(ValueError):
        module.evaluate_experiment(
            module.build_protocol("alum_preparation"), [{**observation(), **change}]
        )


def test_duplicate_evidence_cannot_be_counted_twice():
    module = api()
    with pytest.raises(ValueError):
        module.evaluate_experiment(
            module.build_protocol("alum_preparation"), [observation(), observation()]
        )
