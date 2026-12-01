"""Automatic experiment scoring and optional teacher overrides, independent of ML assets."""

import copy
import importlib
import math

import pytest


def api():
    return importlib.import_module("experiment_evaluation")


def observation(label="weigh", start=2, end=5, identifier="o1"):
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
        assert protocol["inferenceSupported"] is True


def test_recognized_step_scores_graded_and_missing_step_scores_zero_automatically():
    module = api()
    protocol = module.build_protocol("alum_preparation")
    # 3s out of 6s target with high confidence (0.9): 15 * (0.30 + 0.60*0.5 + 0.10*0.5*1.0) = 9.75 -> 10
    result = module.evaluate_experiment(protocol, [observation()])
    by_id = {row["id"]: row for row in result["steps"]}
    assert by_id["weigh"]["status"] == "auto_scored"
    assert by_id["weigh"]["score"] == 10
    assert by_id["weigh"]["score"] < by_id["weigh"]["maxScore"]
    assert by_id["weigh"]["scoreBreakdown"]["adequacyRatio"] == 0.5
    assert by_id["weigh"]["evidence"][0]["start"] == 2
    assert by_id["liquid"]["status"] == "auto_scored"
    assert by_id["liquid"]["score"] == 0
    # 记录步骤模型看不见：不给分也不扣分，总分只按能识别的 90 分折算。
    assert by_id["record"]["status"] == "not_assessable"
    assert by_id["record"]["score"] is None
    assert result["overallScore"] == round(10 / 90 * 100)
    assert result["scoredMaxPoints"] == 90
    assert result["requiresReview"] is False


def test_too_short_evidence_does_not_earn_points():
    module = api()
    result = module.evaluate_experiment(
        module.build_protocol("alum_preparation"),
        [observation(start=2, end=2.5), observation("heat", 8, 18, "o2")],
    )
    by_id = {row["id"]: row for row in result["steps"]}
    assert by_id["weigh"]["score"] == 0
    # 10s meets heat fullSeconds=10 with confidence 0.9, but missing predecessor 'liquid' caps it at 14/15.
    assert by_id["heat"]["score"] == 14


def test_actions_from_another_experiment_earn_nothing():
    module = api()
    result = module.evaluate_experiment(
        module.build_protocol("hydra_acid"), [observation()]
    )
    assert not any(row["evidence"] for row in result["steps"])
    assert result["unexpectedObservations"][0]["label"] == "weigh"
    assert result["overallScore"] == 0


def test_no_recognized_action_gives_no_score_rather_than_zero():
    module = api()
    for observations in ([], [observation("unknown")], [observation("background")]):
        result = module.evaluate_experiment(
            module.build_protocol("alum_preparation"), observations
        )
        assert result["overallScore"] is None
        assert all(row["score"] is None for row in result["steps"])
        assert result["scoringNote"]


def test_model_failure_gives_no_score_rather_than_zero():
    module = api()
    result = module.evaluate_experiment(
        module.build_protocol("alum_preparation"),
        [observation()],
        {"error": "模型不可用"},
    )
    assert result["overallScore"] is None
    assert all(row["score"] is None for row in result["steps"])


def test_pendulum_is_scored_from_its_own_actions():
    module = api()
    protocol = module.build_protocol("mechanics")
    assert protocol["inferenceSupported"] is True
    assert sum(step["maxScore"] for step in protocol["steps"]) == 100
    result = module.evaluate_experiment(
        protocol,
        [
            observation("measure_length", 1, 5, "a"),
            observation("release_timing", 6, 8, "b"),
            observation("observe_timing", 8, 30, "c"),
        ],
    )
    scores = {row["id"]: row["score"] for row in result["steps"]}
    # one length measurement = half; release followed by observing = full; 22 s of 60 s observing
    assert scores == {"length": 13, "diameter": 0, "release": 20, "observe": 7, "record": 0}
    assert result["overallScore"] == 40
    assert result["orderPenalty"] == 0
    assert protocol["accuracyNote"]


def pendulum_scores(*rows):
    module = api()
    result = module.evaluate_experiment(module.build_protocol("mechanics"), list(rows))
    return {row["id"]: (row["score"], row["reason"]) for row in result["steps"]}


def test_pendulum_length_needs_two_separate_measurements_for_full_marks():
    once = pendulum_scores(observation("measure_length", 0, 10, "a"))
    twice = pendulum_scores(observation("measure_length", 0, 10, "a"), observation("measure_length", 20, 30, "b"))
    assert once["length"][0] == 13 and "1 次" in once["length"][1]
    assert twice["length"][0] == 25


def test_pendulum_length_segments_close_together_count_as_one_measurement():
    rows = pendulum_scores(observation("measure_length", 0, 10, "a"), observation("measure_length", 11, 20, "b"))
    assert rows["length"][0] == 13


def test_pendulum_observing_is_scored_by_duration_up_to_thirty_periods():
    short = pendulum_scores(observation("observe_timing", 0, 30, "a"))
    long = pendulum_scores(observation("observe_timing", 0, 45, "a"), observation("observe_timing", 50, 70, "b"))
    assert short["observe"][0] == 10 and "30.0 秒" in short["observe"][1]
    assert long["observe"][0] == 20


def test_pendulum_release_counts_fully_only_when_observing_follows():
    followed = pendulum_scores(observation("release_timing", 10, 12, "a"), observation("observe_timing", 13, 40, "b"))
    alone = pendulum_scores(observation("release_timing", 10, 12, "a"), observation("observe_timing", 30, 40, "b"))
    assert followed["release"][0] == 20
    assert alone["release"][0] == 10 and "观察" in alone["release"][1]


def test_pendulum_diameter_and_record_scale_with_duration():
    rows = pendulum_scores(observation("measure_diameter", 0, 2.5, "a"), observation("write_record", 10, 11.5, "b"))
    assert rows["diameter"][0] == 13
    assert rows["record"][0] == 5


def test_pendulum_evidence_under_one_second_scores_zero():
    rows = pendulum_scores(observation("observe_timing", 0, 0.5, "a"))
    assert rows["observe"][0] == 0


def test_other_experiments_grade_by_adequacy_reliability_and_order():
    module = api()
    # Brief 2s wire_connect (target 10s) must NOT get full 40 marks.
    brief = module.evaluate_experiment(
        module.build_protocol("electricity"), [observation("wire_connect", 0, 2, "a")]
    )
    wire_brief = next(row for row in brief["steps"] if row["id"] == "wire")
    assert 0 < wire_brief["score"] < 40
    assert wire_brief["score"] == 18  # 40 * (0.30 + 0.60*0.2 + 0.10*0.2*1.0) = 17.6 -> 18

    # Overlapping segments must be unioned so duplicate intervals cannot inflate duration.
    overlap = module.evaluate_experiment(
        module.build_protocol("electricity"),
        [observation("wire_connect", 0, 2, "a"), observation("wire_connect", 0.5, 2, "b")],
    )
    wire_overlap = next(row for row in overlap["steps"] if row["id"] == "wire")
    assert wire_overlap["score"] == wire_brief["score"]

    # Low-confidence full duration loses the reliability bonus (36/40 instead of 40/40).
    low_conf = module.evaluate_experiment(
        module.build_protocol("electricity"),
        [{**observation("wire_connect", 0, 10, "a"), "confidence": 0.55}],
    )
    wire_low = next(row for row in low_conf["steps"] if row["id"] == "wire")
    assert wire_low["score"] == 36
    assert wire_low["scoreBreakdown"]["highConfidenceRatio"] == 0.0

    # Full duration + high confidence earns full marks.
    full = module.evaluate_experiment(
        module.build_protocol("electricity"), [observation("wire_connect", 0, 10, "a")]
    )
    wire_full = next(row for row in full["steps"] if row["id"] == "wire")
    assert wire_full["score"] == 40


def test_graded_scoring_edge_cases_from_review():
    module = api()

    # 1. Missing predecessor evidence cannot earn full marks on a dependent step (adjust after wire).
    missing_pred = module.evaluate_experiment(
        module.build_protocol("electricity"), [observation("adjust_instrument", 0, 6, "a")]
    )
    adjust = next(row for row in missing_pred["steps"] if row["id"] == "adjust")
    assert adjust["score"] == 18  # 20 * (0.30 + 0.50*1 + 0.10*1*1 + 0) = 18 < 20
    assert adjust["scoreBreakdown"]["orderRatio"] == 0.0

    # 2. Sub-1s noise on a graded step must NOT trigger global orderPenalty.
    noise_order = module.evaluate_experiment(
        module.build_protocol("electricity"),
        [observation("adjust_instrument", 0, 0.5, "n"), observation("wire_connect", 2, 12, "w")],
    )
    assert next(row for row in noise_order["steps"] if row["id"] == "adjust")["score"] == 0
    assert noise_order["orderPenalty"] == 0
    assert not noise_order["orderWarnings"]

    # 3. Nearly-full duration (3.9s / 4s) must NOT round up to full marks (15/15).
    nearly_full = module.evaluate_experiment(
        module.build_protocol("electricity"),
        [observation("write_record", 0, 3.9, "r")],
    )
    rec = next(row for row in nearly_full["steps"] if row["id"] == "record")
    assert rec["score"] == 14
    assert rec["score"] < rec["maxScore"]

    # 4. Tiny 0.01s glitch cannot count as a second valid repeat for insert_pin.
    tiny_repeat = module.evaluate_experiment(
        module.build_protocol("optics"),
        [
            observation("handle_equipment", 0, 6, "p"),
            observation("insert_pin", 7, 8, "a"),
            observation("insert_pin", 12, 12.01, "glitch"),
        ],
    )
    pin = next(row for row in tiny_repeat["steps"] if row["id"] == "pin")
    assert pin["score"] < pin["maxScore"]
    assert pin["scoreBreakdown"]["adequacyRatio"] == 0.5

    # 5. Zero-confidence evidence is filtered out before grading.
    zero_conf = module.evaluate_experiment(
        module.build_protocol("electricity"),
        [{**observation("wire_connect", 0, 10, "z"), "confidence": 0.0}],
    )
    assert next(row for row in zero_conf["steps"] if row["id"] == "wire")["score"] == 0
    assert zero_conf["rubricVersion"] == "experiment-auto-score-v3"


def test_order_check_uses_video_times_instead_of_reordering_evidence_to_fit_steps():
    module = api()
    protocol = module.build_protocol("hydra_acid")
    # microscope (target 10s, after pipette) runs 1..11 BEFORE pipette (target 6s) 12..18.
    result = module.evaluate_experiment(
        protocol,
        [
            observation("microscope_operate", 1, 11, "early"),
            observation("drip_titrate", 12, 18, "late"),
        ],
    )
    assert result["orderWarnings"]
    microscope = next(
        row for row in result["steps"] if "microscope_operate" in row["acceptedLabels"]
    )
    pipette = next(
        row for row in result["steps"] if "drip_titrate" in row["acceptedLabels"]
    )
    assert microscope["evidence"][0]["start"] == 1
    # Full duration + high confidence, but out-of-order loses the 10% order points: 25 * 0.9 = 22.5 -> 23
    assert microscope["score"] == 23
    assert microscope["scoreBreakdown"]["orderRatio"] == 0.0
    assert pipette["score"] == 25
    # Graded step already penalized order internally; global orderPenalty does not double-penalize.
    assert result["orderPenalty"] == 0
    assert result["overallScore"] == round((23 + 25) / 80 * 100)


def test_custom_and_unsupported_experiments_preserve_their_actual_steps():
    module = api()
    names = ["连接电路", "读取电压"]
    protocol = module.build_protocol(
        "custom-circuit", experiment_name="电路连接与测量", steps=names
    )
    assert [row["name"] for row in protocol["steps"]] == names
    assert protocol["inferenceSupported"] is False
    result = module.evaluate_experiment(protocol, [observation("stir_mix")])
    assert all(row["status"] == "not_assessable" for row in result["steps"])
    assert result["overallScore"] is None
    assert result["scoringNote"]


def test_teacher_override_is_optional_and_recomputes_the_automatic_total():
    module = api()
    base = module.evaluate_experiment(
        module.build_protocol("alum_preparation"), [observation()]
    )
    original = copy.deepcopy(base)
    changed = module.apply_teacher_review(
        base, [{"stepId": "weigh", "score": 0, "comment": "复核视频后确认未完成"}]
    )
    assert changed["steps"][0]["status"] == "reviewed"
    assert changed["steps"][0]["score"] == 0
    assert changed["overallScore"] == 0
    assert base == original
    full = module.apply_teacher_review(
        changed,
        [{"stepId": row["id"], "score": row["maxScore"]} for row in base["steps"]],
    )
    assert full["overallScore"] == 100
    assert full["pendingPoints"] == 0
    cleared = module.apply_teacher_review(full, [{"stepId": "weigh", "score": None}])
    assert cleared["steps"][0]["score"] is None
    assert cleared["steps"][0]["status"] == "not_scored"
    assert cleared["overallScore"] == 100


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


FRONTEND_EXPERIMENTS = (
    "parallelogram", "hooke_spring", "mechanics", "electricity", "optics", "thermodynamics",
    "alum_preparation", "chromatography", "titration", "redox", "precipitation", "organic",
    "hydra_acid", "hydra_anesthesia", "planaria_cutting", "microscope", "dna", "cell", "enzyme",
)
UNIVERSAL_ACTIONS = {
    "handle_equipment", "pour_transfer", "drip_titrate", "stir_mix", "filter", "heat", "weigh",
    "read_instrument", "adjust_instrument", "microscope_operate", "write_record", "observe_result",
    "ph_paper", "solid_handling", "fine_tools", "chromatography", "tlc", "measure_length",
    "measure_diameter", "release_timing", "observe_timing", "pull_scale", "hang_weight",
    "wire_connect", "insert_pin",
}


def test_every_frontend_experiment_scores_from_the_shared_actions():
    module = api()
    for identifier in FRONTEND_EXPERIMENTS:
        protocol = module.build_protocol(identifier)
        assert protocol["inferenceSupported"] is True, identifier
        assert sum(step["maxScore"] for step in protocol["steps"]) == 100, identifier
        assert protocol["accuracyNote"], identifier
        ids = {step["id"] for step in protocol["steps"]}
        for step in protocol["steps"]:
            assert set(step["acceptedLabels"]) <= UNIVERSAL_ACTIONS, identifier
            assert set(step["after"]) <= ids, identifier


def test_mechanics_step_alignment_appends_deduped_hints_without_changing_scores():
    module = api()
    protocol = module.build_protocol("mechanics")
    obs = [
        observation("measure_length", 1, 5, "a"),
        observation("release_timing", 6, 8, "b"),
        observation("observe_timing", 8, 30, "c"),
    ]
    baseline = module.evaluate_experiment(protocol, obs, {"mode": "pendulum_fusion"})

    hint_length = "动作时序对齐参考：0.45（较高），微阶段相对最弱环节为「读数确认」"
    hint_diameter = "动作时序对齐参考：0.30（中等），建议复核「卡紧对准读数」微阶段动作规范性"
    existing_check = protocol["steps"][2]["qualityChecks"][0]
    aligned_model_info = {
        "mode": "pendulum_fusion",
        "stepAlignment": {
            "version": "step-exemplars-v1",
            "steps": {
                "length": {"hint": hint_length, "dtwScore": 0.45, "level": "high"},
                "diameter": {"hint": hint_diameter, "dtwScore": 0.30, "level": "medium"},
                "release": {"hint": existing_check, "dtwScore": 0.50, "level": "high"},
            },
        },
    }
    with_alignment = module.evaluate_experiment(protocol, obs, aligned_model_info)

    assert with_alignment["overallScore"] == baseline["overallScore"]
    assert with_alignment["scoredPoints"] == baseline["scoredPoints"]
    assert with_alignment["orderPenalty"] == baseline["orderPenalty"]
    base_by_id = {row["id"]: row for row in baseline["steps"]}
    align_by_id = {row["id"]: row for row in with_alignment["steps"]}
    for step_id in base_by_id:
        assert align_by_id[step_id]["score"] == base_by_id[step_id]["score"]
        assert align_by_id[step_id]["status"] == base_by_id[step_id]["status"]
        assert align_by_id[step_id]["reason"] == base_by_id[step_id]["reason"]

    # length has evidence -> hint appended once
    assert hint_length in align_by_id["length"]["qualityChecks"]
    assert align_by_id["length"]["qualityChecks"].count(hint_length) == 1
    # diameter has NO evidence -> hint NOT appended
    assert hint_diameter not in align_by_id["diameter"]["qualityChecks"]
    # release hint duplicates existing qualityCheck -> deduplicated
    assert align_by_id["release"]["qualityChecks"].count(existing_check) == 1

    # non-mechanics protocol ignores stepAlignment completely
    alum = module.build_protocol("alum_preparation")
    alum_with = module.evaluate_experiment(
        alum,
        [observation("weigh", 1, 5, "w1")],
        {"stepAlignment": {"steps": {"weigh": {"hint": "不应追加"}}}},
    )
    alum_by_id = {row["id"]: row for row in alum_with["steps"]}
    assert "不应追加" not in alum_by_id["weigh"]["qualityChecks"]


def test_experiment_inference_step_alignment_flag_gated_by_env(monkeypatch):
    import experiment_inference as inference

    module = api()
    mechanics = module.build_protocol("mechanics")
    alum = module.build_protocol("alum_preparation")

    monkeypatch.delenv("LAB_PENDULUM_STEP_ALIGNMENT", raising=False)
    fn_default = inference.observer_for(mechanics)
    assert fn_default.keywords.get("step_alignment") is False

    monkeypatch.setenv("LAB_PENDULUM_STEP_ALIGNMENT", "1")
    fn_enabled = inference.observer_for(mechanics)
    assert fn_enabled.keywords.get("step_alignment") is True

    fn_other = inference.observer_for(alum)
    assert "step_alignment" not in fn_other.keywords


def test_teacher_review_handles_legacy_evaluation_missing_order_penalty():
    module = api()
    legacy = module.evaluate_experiment(
        module.build_protocol("alum_preparation"), [observation("weigh", 2, 5, "w1")]
    )
    legacy.pop("orderPenalty", None)
    reviewed = module.apply_teacher_review(
        legacy, [{"stepId": "weigh", "score": 15, "comment": "确认完成"}]
    )
    assert reviewed["overallScore"] == round(15 / 90 * 100)
    assert reviewed["scoredPoints"] == 15


def test_heuristic_only_steps_remain_auto_scored_without_review_gate():
    module = api()
    # Titration & microscope mark structurally quality-sensitive steps as heuristicOnly
    # while still auto-scoring the full 100-point rubric without blocking on teacher review.
    titration_proto = module.build_protocol("titration")
    assert titration_proto["experimentTier"] == "tier1_auto"
    res = module.evaluate_experiment(
        titration_proto,
        [
            observation("pour_transfer", 0, 9, "t1"),
            observation("drip_titrate", 10, 22, "t2"),
            observation("read_instrument", 23, 28, "t3"),
            observation("write_record", 29, 34, "t4"),
        ],
    )
    assert res["experimentTier"] == "tier1_auto"
    assert res["requiresReview"] is False
    assert res["pendingPoints"] == 0
    assert res["overallScore"] is not None and res["overallScore"] > 0
    by_id = {s["id"]: s for s in res["steps"]}
    assert by_id["read"]["status"] == "auto_scored"
    assert by_id["read"]["score"] is not None and by_id["read"]["score"] > 0
    assert by_id["read"].get("heuristicOnly") is True
    assert by_id["record"].get("heuristicOnly") is True
    assert not by_id["titrate"].get("heuristicOnly")

    microscope_proto = module.build_protocol("microscope")
    m_by_id = {s["id"]: s for s in microscope_proto["steps"]}
    assert m_by_id["image"].get("heuristicOnly") is True
    assert m_by_id["draw"].get("heuristicOnly") is True

    # Legacy teacher_confirm specs remain non-blocking and auto-scored.
    legacy_proto = {
        "id": "titration_legacy_tc",
        "name": "滴定兼容测试",
        "version": "experiment-auto-score-v3",
        "rubricStatus": "draft",
        "inferenceSupported": True,
        "steps": [
            {
                "id": "endpoint",
                "name": "终点读数",
                "maxScore": 100,
                "acceptedLabels": ["read_instrument"],
                "qualityChecks": [],
                "after": [],
                "completion": {"kind": "teacher_confirm"},
            },
        ],
    }
    legacy_res = module.evaluate_experiment(
        legacy_proto, [observation("read_instrument", 2, 6, "o1")]
    )
    assert legacy_res["requiresReview"] is False
    assert legacy_res["overallScore"] == 100
    assert legacy_res["steps"][0]["status"] == "auto_scored"
    assert legacy_res["steps"][0].get("heuristicOnly") is True
