"""Unit tests for Unified Universal v4 routing, demo allowlist, per-experiment rollback & dynamic accuracyNote."""

from __future__ import annotations

from pathlib import Path

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_universal_v4_packaged_and_complete() -> None:
    assert inf.universal_v4_available() is True
    assert (inf.UNIVERSAL_V4_DIR / "DEPLOYMENT.json").is_file()


def test_universal_v4_off_by_default_and_enabled_by_master_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LAB_ENABLE_SPECIALISTS",
        "LAB_UNIVERSAL_V4_MODEL",
        "LAB_ELECTRICITY_MODEL",
        "LAB_PHYSICS_FORCE_MODEL",
        "LAB_HOOKE_SPRING_MODEL",
        "LAB_WETLAB_MODEL",
        "LAB_MICROSCOPE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    assert inf.resolve_universal_v4_model() == "off"

    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "off")
    assert inf.resolve_universal_v4_model() == "v4_2"

    # All 8 approved demo experiments route to unified Universal v4!
    for exp_id in inf.UNIVERSAL_V4_EXPERIMENTS:
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_fn.keywords.get("universal_v4_model") == "v4_2"
        assert obs_fn.keywords.get("universal_v4_experiment") == exp_id

    # Electricity stays on Real33 specialist, thermodynamics stays on wetlab specialist,
    # cell/optics/enzyme stay on old universal!
    assert inf.observer_for(ev.build_protocol("electricity")).keywords.get("electricity_model") == "real33_joint_w20"
    assert inf.observer_for(ev.build_protocol("thermodynamics")).keywords.get("wetlab_model") == "wave2_heads"
    for exp_id in ("cell", "optics", "enzyme"):
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        assert not any(k.endswith("_model") for k in obs_fn.keywords)

    # Explicit LAB_UNIVERSAL_V4_MODEL=off cleanly rolls back to legacy specialists / universal
    monkeypatch.setenv("LAB_UNIVERSAL_V4_MODEL", "off")
    assert inf.observer_for(ev.build_protocol("parallelogram")).keywords.get("physics_force_model") == "wave3c_heads"
    assert inf.observer_for(ev.build_protocol("microscope")).keywords.get("microscope_model") == "wave3_heads"


def test_build_command_universal_v4_uses_viterbi_and_v4_dir(tmp_path: Path) -> None:
    cmd, _, msg = inf.build_inference_command(
        Path("python"),
        ["handle_equipment", "pull_scale", "write_record"],
        "vid.mp4",
        tmp_path,
        universal_v4_model="v4_2",
        universal_v4_experiment="parallelogram",
    )
    assert "统一动作模型 v4" in msg
    assert "--action-model" in cmd and cmd[cmd.index("--action-model") + 1] == "universal_v4"
    assert "--universal-v4-dir" in cmd
    assert "--temporal-decoder" in cmd and cmd[cmd.index("--temporal-decoder") + 1] == "viterbi"
    assert "--experiment" in cmd and cmd[cmd.index("--experiment") + 1] == "parallelogram"


def test_dynamic_accuracy_note_for_universal_v4() -> None:
    proto = ev.build_protocol("microscope")
    res = ev.evaluate_experiment(
        proto,
        [{"id": "o1", "label": "microscope_operate", "start": 1.0, "end": 5.0, "confidence": 0.9}],
        {"specialistModelId": "universal-v4.3-unified", "specialistDir": "universal-v4", "decoder": "viterbi"},
    )
    note = res["accuracyNote"] or ""
    assert "universal-v4.3" in note and "离线评测" in note
