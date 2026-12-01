"""Unit tests for Wave 2 wet-lab specialist routing, rollback & 16-experiment zero-regression isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_resolve_wetlab_model_defaults_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_WETLAB_MODEL", raising=False)
    assert inf.resolve_wetlab_model() == "universal"
    for val in ("", "universal", "off", "0", "false"):
        assert inf.resolve_wetlab_model(val) == "universal"
    for val in ("wave2_heads", "specialist", "on", "1", "true", "WAVE2_HEADS"):
        assert inf.resolve_wetlab_model(val) == "wave2_heads"
    assert inf.resolve_wetlab_model("bogus") == "universal"


def test_wetlab_specialist_packaged_and_complete() -> None:
    assert inf.wetlab_specialist_available() is True
    assert (inf.WETLAB_SPECIALIST_DIR / "DEPLOYMENT.json").is_file()


def test_build_command_approved_wetlab_experiments_use_viterbi(tmp_path: Path) -> None:
    for exp_id in ("dna", "thermodynamics", "titration"):
        cmd, _, msg = inf.build_inference_command(
            Path("python"),
            ["pour_transfer", "observe_result"],
            "vid.mp4",
            tmp_path,
            wetlab_model="wave2_heads",
            wetlab_experiment=exp_id,
        )
        assert "湿实验专用模型" in msg
        assert "--action-model" in cmd and cmd[cmd.index("--action-model") + 1] == "v3_dino_blend"
        assert "--temporal-decoder" in cmd and cmd[cmd.index("--temporal-decoder") + 1] == "viterbi"
        assert "--experiment" in cmd and cmd[cmd.index("--experiment") + 1] == exp_id
        assert "--viterbi-order-penalty" in cmd and cmd[cmd.index("--viterbi-order-penalty") + 1] == "1.0"


def test_missing_wetlab_dir_falls_back_to_universal(tmp_path: Path) -> None:
    cmd, _, msg = inf.build_inference_command(
        Path("python"),
        ["drip_titrate"],
        "vid.mp4",
        tmp_path,
        wetlab_model="wave2_heads",
        wetlab_experiment="titration",
        wetlab_specialist_dir=tmp_path / "missing",
    )
    assert "通用模型" in msg
    assert "--model-dir" not in cmd


def test_16_other_experiments_including_redox_precip_enzyme_unaffected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_WETLAB_MODEL", "wave2_heads")
    monkeypatch.delenv("LAB_ELECTRICITY_MODEL", raising=False)
    monkeypatch.delenv("LAB_PHYSICS_FORCE_MODEL", raising=False)
    for exp_id in ev._PROTOCOLS:
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        if exp_id in ("dna", "thermodynamics", "titration"):
            assert obs_fn.keywords.get("wetlab_model") == "wave2_heads"
            assert obs_fn.keywords.get("wetlab_experiment") == exp_id
        else:
            assert "wetlab_model" not in obs_fn.keywords


def test_wetlab_wave4_v5_packaged_routing_and_accuracy_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert inf.wetlab_v5_available() is True
    assert (inf.WETLAB_V5_DIR / "DEPLOYMENT.json").is_file()
    for val in ("wave4_v5", "wetlab_v5", "wave4", "v5", "WAVE4_V5"):
        assert inf.resolve_wetlab_model(val) == "wave4_v5"

    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")
    monkeypatch.setenv("LAB_WETLAB_MODEL", "wave4_v5")
    monkeypatch.delenv("LAB_UNIVERSAL_V5_MODEL", raising=False)
    for exp_id in ("dna", "thermodynamics", "titration"):
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_fn.keywords.get("wetlab_model") == "wave4_v5"
        assert obs_fn.keywords.get("wetlab_experiment") == exp_id

        cmd, _, msg = inf.build_inference_command(
            Path("python"),
            ["heat", "read_instrument"],
            "vid.mp4",
            tmp_path,
            wetlab_model="wave4_v5",
            wetlab_experiment=exp_id,
        )
        assert "Wave 4" in msg
        assert cmd[cmd.index("--action-model") + 1] == "universal_v5"
        assert cmd[cmd.index("--universal-v5-dir") + 1] == str(inf.WETLAB_V5_DIR)

        proto = ev.build_protocol(exp_id)
        lbl = proto["steps"][0]["acceptedLabels"][0]
        res = ev.evaluate_experiment(
            proto,
            [{"id": "o1", "label": lbl, "start": 1.0, "end": 5.0, "confidence": 0.9}],
            {"specialistModelId": "wetlab-v5-wave4-vjepa2", "specialistDir": "wetlab-v5-wave4", "decoder": "viterbi"},
        )
        note = res["accuracyNote"] or ""
        assert "Wave 4" in note and "F1@0.50" in note

    # Pure 19/19 unified mode (LAB_UNIVERSAL_V5_MODEL=all) still overrides wetlab wave4_v5
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "all")
    obs_all = inf.observer_for(ev.build_protocol("thermodynamics"))
    assert obs_all.keywords.get("universal_v5_model") == "all"
    assert "wetlab_model" not in obs_all.keywords
