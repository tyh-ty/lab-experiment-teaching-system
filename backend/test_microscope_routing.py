"""Unit tests for Wave 3 microscope specialist routing, rollback & 18-experiment isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_resolve_microscope_model_defaults_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_MICROSCOPE_MODEL", raising=False)
    assert inf.resolve_microscope_model() == "universal"
    for val in ("", "universal", "off", "0", "false"):
        assert inf.resolve_microscope_model(val) == "universal"
    for val in ("wave3_heads", "specialist", "on", "1", "true", "WAVE3_HEADS"):
        assert inf.resolve_microscope_model(val) == "wave3_heads"
    assert inf.resolve_microscope_model("invalid") == "universal"


def test_microscope_specialist_packaged_and_complete() -> None:
    assert inf.microscope_specialist_available() is True
    assert (inf.MICROSCOPE_SPECIALIST_DIR / "DEPLOYMENT.json").is_file()


def test_build_command_microscope_uses_viterbi(tmp_path: Path) -> None:
    cmd, _, msg = inf.build_inference_command(
        Path("python"),
        ["handle_equipment", "microscope_operate", "observe_result", "write_record"],
        "vid.mp4",
        tmp_path,
        microscope_model="wave3_heads",
    )
    assert "显微镜专用模型" in msg
    assert "--action-model" in cmd and cmd[cmd.index("--action-model") + 1] == "v3_dino_blend"
    assert "--temporal-decoder" in cmd and cmd[cmd.index("--temporal-decoder") + 1] == "viterbi"
    assert "--experiment" in cmd and cmd[cmd.index("--experiment") + 1] == "microscope"
    assert "--viterbi-order-penalty" in cmd and cmd[cmd.index("--viterbi-order-penalty") + 1] == "1.0"


def test_missing_microscope_dir_falls_back_to_universal(tmp_path: Path) -> None:
    cmd, _, msg = inf.build_inference_command(
        Path("python"),
        ["microscope_operate"],
        "vid.mp4",
        tmp_path,
        microscope_model="wave3_heads",
        microscope_specialist_dir=tmp_path / "missing",
    )
    assert "通用模型" in msg
    assert "--model-dir" not in cmd


def test_18_other_experiments_unaffected_when_microscope_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_MICROSCOPE_MODEL", "wave3_heads")
    monkeypatch.delenv("LAB_ELECTRICITY_MODEL", raising=False)
    monkeypatch.delenv("LAB_PHYSICS_FORCE_MODEL", raising=False)
    monkeypatch.delenv("LAB_WETLAB_MODEL", raising=False)
    for exp_id in ev._PROTOCOLS:
        obs_fn = inf.observer_for(ev.build_protocol(exp_id))
        if exp_id == "microscope":
            assert obs_fn.keywords.get("microscope_model") == "wave3_heads"
        else:
            assert "microscope_model" not in obs_fn.keywords
