"""Unit tests for LAB_ENABLE_SPECIALISTS master switch, per-specialist rollback, and dynamic accuracyNote."""

from __future__ import annotations

import hashlib
import json

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_master_switch_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LAB_ENABLE_SPECIALISTS",
        "LAB_ELECTRICITY_MODEL",
        "LAB_PHYSICS_FORCE_MODEL",
        "LAB_WETLAB_MODEL",
        "LAB_MICROSCOPE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    assert inf.resolve_specialists_enabled() is False
    assert inf.resolve_electricity_model() == "universal"
    assert inf.resolve_physics_force_model() == "universal"
    assert inf.resolve_wetlab_model() == "universal"
    assert inf.resolve_microscope_model() == "universal"


def test_master_switch_enables_only_approved_7_experiments_and_allows_single_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "LAB_ELECTRICITY_MODEL",
        "LAB_PHYSICS_FORCE_MODEL",
        "LAB_WETLAB_MODEL",
        "LAB_MICROSCOPE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")

    assert inf.resolve_electricity_model() == "real33_joint_w20"
    assert inf.resolve_physics_force_model() == "wave3c_heads"
    assert inf.resolve_wetlab_model() == "wave2_heads"
    assert inf.resolve_microscope_model() == "wave3_heads"

    # Single-specialist rollback overrides master switch
    monkeypatch.setenv("LAB_WETLAB_MODEL", "universal")
    assert inf.resolve_wetlab_model() == "universal"
    assert inf.resolve_electricity_model() == "real33_joint_w20"

    # Explicit invalid value falls back to universal (never silently uses master switch)
    monkeypatch.setenv("LAB_ELECTRICITY_MODEL", "not_a_model")
    assert inf.resolve_electricity_model() == "universal"

    # Optics stays on old universal under default LAB_ENABLE_SPECIALISTS=1 (cell promoted to v5.1)
    assert not any(k.endswith("_model") for k in inf.observer_for(ev.build_protocol("optics")).keywords)

    # Under LAB_ENABLE_SPECIALISTS=1, approved 9 experiments route to unified Universal v5;
    # setting LAB_UNIVERSAL_V5_MODEL=off + LAB_UNIVERSAL_V4_MODEL=off cleanly rolls back to legacy physics-force specialist
    # (where hooke_spring still requires explicit opt-in).
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "off")
    monkeypatch.setenv("LAB_UNIVERSAL_V4_MODEL", "off")
    monkeypatch.delenv("LAB_HOOKE_SPRING_MODEL", raising=False)
    monkeypatch.delenv("LAB_PHYSICS_FORCE_MODEL", raising=False)
    assert inf.observer_for(ev.build_protocol("parallelogram")).keywords.get("physics_force_model") == "wave3c_heads"
    assert "physics_force_model" not in inf.observer_for(ev.build_protocol("hooke_spring")).keywords
    monkeypatch.setenv("LAB_HOOKE_SPRING_MODEL", "wave3c_heads")
    assert inf.observer_for(ev.build_protocol("hooke_spring")).keywords.get("physics_force_model") == "wave3c_heads"


def test_dynamic_accuracy_note_follows_actual_specialist_and_reverts_on_universal() -> None:
    elec_proto = ev.build_protocol("electricity")
    obs = [{"id": "o1", "label": "wire_connect", "start": 1.0, "end": 5.0, "confidence": 0.9}]

    # A universal fallback has its own evidence, separate from the configured specialist.
    res_uni = ev.evaluate_experiment(elec_proto, obs, {"specialistModelId": "universal"})
    assert "通用动作模型" in res_uni["accuracyNote"]
    assert "%" not in res_uni["accuracyNote"]
    assert "接线动作尚未认对过" not in elec_proto["accuracyNote"]

    # Electricity specialist reads real DEPLOYMENT.json metrics
    res_spec = ev.evaluate_experiment(
        elec_proto,
        obs,
        {"specialistModelId": "electricity-real33-b3d400-joint", "specialistDir": "electricity-real33-b3d400-joint", "decoder": "viterbi"},
    )
    note = res_spec["accuracyNote"] or ""
    assert "Real33" in note and "Blind v1" in note and "5 条" in note
    assert "89.88%" in note and "78.56%" in note

    # Physics-force, wetlab, and microscope specialists also emit real DEPLOYMENT.json notes
    for exp_id, spec_id, spec_dir, expected_token in (
        ("parallelogram", "physics-force-wave3c-heads", "physics-force-specialist", "拉测力计"),
        ("hooke_spring", "physics-force-wave3c-heads", "physics-force-specialist", "挂钩码"),
        ("dna", "wetlab-wave2-heads", "wetlab-specialist", "DNA"),
        ("thermodynamics", "wetlab-wave2-heads", "wetlab-specialist", "热学"),
        ("titration", "wetlab-wave2-heads", "wetlab-specialist", "滴定"),
        ("microscope", "microscope-wave3-heads", "microscope-specialist", "显微镜"),
    ):
        proto = ev.build_protocol(exp_id)
        lbl = proto["steps"][0]["acceptedLabels"][0]
        res = ev.evaluate_experiment(
            proto,
            [{"id": "o1", "label": lbl, "start": 1.0, "end": 5.0, "confidence": 0.9}],
            {"specialistModelId": spec_id, "specialistDir": spec_dir, "decoder": "viterbi"},
        )
        assert expected_token in (res["accuracyNote"] or "")
        assert "离线评测" in (res["accuracyNote"] or "")

@pytest.mark.parametrize("payload", [
    None,
    "{invalid",
    json.dumps({"model_id": "different-model", "benchmarks": {
        "confirm_v2_by_experiment": {"microscope": {"window_acc": 1.0}}
    }}),
    json.dumps({"model_id": "microscope-v5-wave5-vjepa2", "benchmarks": {
        "confirm_v2_by_experiment": {"microscope": {"window_acc": 1.5}}
    }}),
])
def test_unusable_specialist_manifest_does_not_reuse_default_metrics(tmp_path, monkeypatch, payload):
    protocol = ev.build_protocol("microscope")
    monkeypatch.setattr(ev, "_MODELS_ROOT", tmp_path)
    directory = tmp_path / "microscope-v5-wave5"
    directory.mkdir()
    if payload is not None:
        (directory / "DEPLOYMENT.json").write_text(payload, encoding="utf-8")
    info = {"specialistModelId": "microscope-v5-wave5-vjepa2", "specialistDir": directory.name}
    note = ev.evaluate_experiment(protocol, [], info)["accuracyNote"]
    assert note == ev.NO_BENCHMARK_NOTE


def test_missing_runtime_identity_does_not_borrow_protocol_benchmark():
    protocol = ev.build_protocol("microscope")
    assert "%" in protocol["accuracyNote"]
    for info in (None, {}, {"error": "inference failed"}):
        assert ev.evaluate_experiment(protocol, [], info)["accuracyNote"] == ev.UNKNOWN_MODEL_NOTE

def test_pendulum_reference_identifies_both_fusion_packages_before_displaying_scores():
    info = {"mode": "pendulum_fusion", "fusionAlpha": 0.25}
    assert "%" not in ev.accuracy_note_for_model("mechanics", info)
    info["manifestHashes"] = {
        name: hashlib.sha256((ev._MODELS_ROOT / name / "DEPLOYMENT.json").read_bytes()).hexdigest()
        for name in ("pendulum-round5", "pendulum-round5-masked")
    }
    note = ev.accuracy_note_for_model("mechanics", info)
    assert "96.64%" in note and "66.53%" in note
    info["manifestHashes"]["pendulum-round5-masked"] = "changed"
    assert "%" not in ev.accuracy_note_for_model("mechanics", info)
