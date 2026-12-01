"""Unit tests for Unified Universal v5 (0.5 Hz V-JEPA 2) routing, rollback to v4.3 & dynamic accuracyNote."""

from __future__ import annotations

from pathlib import Path

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_universal_v5_packaged_and_complete() -> None:
    assert inf.universal_v5_available() is True
    assert (inf.UNIVERSAL_V5_DIR / "DEPLOYMENT.json").is_file()


def test_universal_v5_off_by_default_and_enabled_by_master_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LAB_ENABLE_SPECIALISTS",
        "LAB_UNIVERSAL_V5_MODEL",
        "LAB_UNIVERSAL_V4_MODEL",
        "LAB_ELECTRICITY_MODEL",
        "LAB_PHYSICS_FORCE_MODEL",
        "LAB_HOOKE_SPRING_MODEL",
        "LAB_WETLAB_MODEL",
        "LAB_MICROSCOPE_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    assert inf.resolve_universal_v5_model() == "off"

    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")
    assert inf.resolve_universal_v5_model() == "v5_vjepa2"

    # All 10 approved demo experiments route to unified Universal v5!
    for exp_id in inf.UNIVERSAL_V5_EXPERIMENTS:
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_fn.keywords.get("universal_v5_model") == "v5_vjepa2"
        assert obs_fn.keywords.get("universal_v5_experiment") == exp_id

    # Electricity stays on Real33, thermodynamics stays on wetlab specialist, optics stays on universal
    assert inf.observer_for(ev.build_protocol("electricity")).keywords.get("electricity_model") == "real33_joint_w20"
    assert inf.observer_for(ev.build_protocol("thermodynamics")).keywords.get("wetlab_model") == "wave2_heads"
    assert not any(k.endswith("_model") for k in inf.observer_for(ev.build_protocol("optics")).keywords)
    # Chromatography promoted to universal_v5 (+23.33pp on 3 independent creators) while other 4 stay on universal fallback
    assert inf.observer_for(ev.build_protocol("chromatography")).keywords.get("universal_v5_model") == "v5_vjepa2"
    for exp_id in ("alum_preparation", "hydra_acid", "hydra_anesthesia", "planaria_cutting"):
        assert not any(k.endswith("_model") for k in inf.observer_for(ev.build_protocol(exp_id)).keywords)

    # Explicit LAB_UNIVERSAL_V5_MODEL=off cleanly rolls back to Universal v4.3 / universal fallback!
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "off")
    assert inf.observer_for(ev.build_protocol("parallelogram")).keywords.get("universal_v4_model") == "v4_2"
    assert inf.observer_for(ev.build_protocol("hooke_spring")).keywords.get("universal_v4_model") == "v4_2"
    assert not any(k.endswith("_model") for k in inf.observer_for(ev.build_protocol("chromatography")).keywords)


def test_universal_v5_all_mode_routes_all_19_frontend_experiments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "all")
    all_ids = sorted(ev._PROTOCOLS.keys())
    assert len(all_ids) == 19
    for exp_id in all_ids:
        proto = ev.build_protocol(exp_id)
        obs_fn = inf.observer_for(proto)
        assert obs_fn.keywords.get("universal_v5_model") == "all", f"{exp_id} was intercepted before v5 all mode"
        assert obs_fn.keywords.get("universal_v5_experiment") == exp_id
        cmd, _, msg = inf.build_inference_command(
            Path("python"),
            obs_fn.args[0],
            "vid.mp4",
            tmp_path,
            universal_v5_model="all",
            universal_v5_experiment=exp_id,
        )
        assert "--action-model" in cmd and cmd[cmd.index("--action-model") + 1] == "universal_v5"
        assert "--universal-v5-dir" in cmd
        assert "--pendulum-model" not in cmd
        assert "统一动作模型 v5" in msg


def test_build_command_universal_v5_uses_viterbi_and_v5_dir(tmp_path: Path) -> None:
    cmd, _, msg = inf.build_inference_command(
        Path("python"),
        ["handle_equipment", "hang_weight", "read_instrument", "write_record"],
        "vid.mp4",
        tmp_path,
        universal_v5_model="v5_vjepa2",
        universal_v5_experiment="hooke_spring",
    )
    assert "统一动作模型 v5" in msg
    assert "--action-model" in cmd and cmd[cmd.index("--action-model") + 1] == "universal_v5"
    assert "--universal-v5-dir" in cmd
    assert "--temporal-decoder" in cmd and cmd[cmd.index("--temporal-decoder") + 1] == "viterbi"
    assert "--experiment" in cmd and cmd[cmd.index("--experiment") + 1] == "hooke_spring"


def test_dynamic_accuracy_note_for_universal_v5() -> None:
    proto = ev.build_protocol("hooke_spring")
    res = ev.evaluate_experiment(
        proto,
        [{"id": "o1", "label": "hang_weight", "start": 1.0, "end": 5.0, "confidence": 0.9}],
        {"specialistModelId": "universal-v5.1-vjepa2-unified", "specialistDir": "universal-v5", "decoder": "viterbi"},
    )
    note = res["accuracyNote"] or ""
    assert "universal-v5" in note and "V-JEPA" in note and "离线评测" in note
