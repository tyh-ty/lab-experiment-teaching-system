"""Unit tests for Wave 5 physics-force & microscope v5-VJEPA2 specialist packaging, routing, and accuracyNote."""

from __future__ import annotations

from pathlib import Path

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_wave5_v5_packages_complete_and_aliases() -> None:
    assert inf.physics_force_v5_available() is True
    assert (inf.PHYSICS_FORCE_V5_DIR / "DEPLOYMENT.json").is_file()
    assert inf.microscope_v5_available() is True
    assert (inf.MICROSCOPE_V5_DIR / "DEPLOYMENT.json").is_file()

    for val in ("wave5_v5", "force_v5", "wave5", "v5", "WAVE5_V5"):
        assert inf.resolve_physics_force_model(val) == "wave5_v5"
    for val in ("wave5_v5", "microscope_v5", "wave5", "v5", "WAVE5_V5"):
        assert inf.resolve_microscope_model(val) == "wave5_v5"


def test_wave5_v5_routing_commands_and_accuracy_notes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")
    monkeypatch.setenv("LAB_PHYSICS_FORCE_MODEL", "wave5_v5")
    monkeypatch.setenv("LAB_MICROSCOPE_MODEL", "wave5_v5")
    monkeypatch.delenv("LAB_UNIVERSAL_V5_MODEL", raising=False)
    monkeypatch.delenv("LAB_HOOKE_SPRING_MODEL", raising=False)

    for exp_id in ("parallelogram", "hooke_spring"):
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_fn.keywords.get("physics_force_model") == "wave5_v5"
        assert obs_fn.keywords.get("physics_force_experiment") == exp_id
        cmd, _, msg = inf.build_inference_command(
            Path("python"),
            ["handle_equipment"],
            "vid.mp4",
            tmp_path,
            physics_force_model="wave5_v5",
            physics_force_experiment=exp_id,
        )
        assert "Wave 5" in msg
        assert cmd[cmd.index("--action-model") + 1] == "universal_v5"
        assert cmd[cmd.index("--universal-v5-dir") + 1] == str(inf.PHYSICS_FORCE_V5_DIR)

        proto = ev.build_protocol(exp_id)
        lbl = proto["steps"][0]["acceptedLabels"][0]
        res = ev.evaluate_experiment(
            proto,
            [{"id": "o1", "label": lbl, "start": 1.0, "end": 5.0, "confidence": 0.9}],
            {"specialistModelId": "physics-force-v5-wave5-vjepa2", "specialistDir": "physics-force-v5-wave5", "decoder": "viterbi"},
        )
        note = res["accuracyNote"] or ""
        assert "Wave 5" in note and "F1@0.50" in note

    obs_mic = inf.observer_for(ev.build_protocol("microscope"))
    assert obs_mic.keywords.get("microscope_model") == "wave5_v5"
    cmd_m, _, msg_m = inf.build_inference_command(
        Path("python"),
        ["microscope_operate"],
        "vid.mp4",
        tmp_path,
        microscope_model="wave5_v5",
    )
    assert "Wave 5" in msg_m
    assert cmd_m[cmd_m.index("--action-model") + 1] == "universal_v5"
    assert cmd_m[cmd_m.index("--universal-v5-dir") + 1] == str(inf.MICROSCOPE_V5_DIR)

    mic_proto = ev.build_protocol("microscope")
    res_m = ev.evaluate_experiment(
        mic_proto,
        [{"id": "o1", "label": "microscope_operate", "start": 1.0, "end": 5.0, "confidence": 0.9}],
        {"specialistModelId": "microscope-v5-wave5-vjepa2", "specialistDir": "microscope-v5-wave5", "decoder": "viterbi"},
    )
    assert "Wave 5" in (res_m["accuracyNote"] or "") and "F1@0.50" in (res_m["accuracyNote"] or "")

    # Pure 19/19 unified mode (LAB_UNIVERSAL_V5_MODEL=all) still overrides Wave 5 specialists
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "all")
    for exp_id in ("parallelogram", "hooke_spring", "microscope"):
        obs_all = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_all.keywords.get("universal_v5_model") == "all"
        assert "physics_force_model" not in obs_all.keywords
        assert "microscope_model" not in obs_all.keywords
