"""Unit tests for Wave 1 physics_force specialist routing, rollback & 17-experiment isolation."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_resolve_physics_force_model_defaults_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_PHYSICS_FORCE_MODEL", raising=False)
    assert inf.resolve_physics_force_model() == "universal"
    for val in ("", "universal", "off", "0", "false"):
        assert inf.resolve_physics_force_model(val) == "universal"
    for val in ("wave3c_heads", "wave1_heads", "specialist", "on", "1", "true", "WAVE3C_HEADS"):
        assert inf.resolve_physics_force_model(val) == "wave3c_heads"
    assert inf.resolve_physics_force_model("invalid_value") == "universal"


def test_physics_force_specialist_packaged_and_complete() -> None:
    assert inf.physics_force_specialist_available() is True
    assert (inf.PHYSICS_FORCE_SPECIALIST_DIR / "DEPLOYMENT.json").is_file()


def test_build_command_both_physics_force_experiments_use_viterbi(tmp_path: Path) -> None:
    for exp_id, allowed in (
        ("parallelogram", ["handle_equipment", "pull_scale", "write_record"]),
        ("hooke_spring", ["handle_equipment", "hang_weight", "read_instrument", "write_record"]),
    ):
        cmd, _, msg = inf.build_inference_command(
            Path("python"),
            allowed,
            "vid.mp4",
            tmp_path,
            physics_force_model="wave3c_heads",
            physics_force_experiment=exp_id,
        )
        assert "力学专用模型" in msg
        assert "--action-model" in cmd and cmd[cmd.index("--action-model") + 1] == "v3_dino_blend"
        assert "--temporal-decoder" in cmd and cmd[cmd.index("--temporal-decoder") + 1] == "viterbi"
        assert "--experiment" in cmd and cmd[cmd.index("--experiment") + 1] == exp_id
        assert "--viterbi-order-penalty" in cmd and cmd[cmd.index("--viterbi-order-penalty") + 1] == "1.0"


def test_missing_specialist_dir_falls_back_to_universal(tmp_path: Path) -> None:
    cmd, _, msg = inf.build_inference_command(
        Path("python"),
        ["pull_scale"],
        "vid.mp4",
        tmp_path,
        physics_force_model="wave3c_heads",
        physics_force_experiment="parallelogram",
        physics_force_specialist_dir=tmp_path / "missing",
    )
    assert "通用模型" in msg
    assert "--model-dir" not in cmd


def test_17_other_experiments_unaffected_when_physics_force_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_PHYSICS_FORCE_MODEL", "wave3c_heads")
    monkeypatch.delenv("LAB_ELECTRICITY_MODEL", raising=False)
    monkeypatch.delenv("LAB_WETLAB_MODEL", raising=False)
    monkeypatch.delenv("LAB_MICROSCOPE_MODEL", raising=False)
    for exp_id in ev._PROTOCOLS:
        if exp_id in inf.PHYSICS_FORCE_EXPERIMENTS:
            obs_fn = inf.observer_for(ev.build_protocol(exp_id))
            assert obs_fn.keywords.get("physics_force_model") == "wave3c_heads"
            assert obs_fn.keywords.get("physics_force_experiment") == exp_id
        else:
            obs_fn = inf.observer_for(ev.build_protocol(exp_id))
            assert "physics_force_model" not in obs_fn.keywords
