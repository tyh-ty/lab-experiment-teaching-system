"""Persisted model selection, override precedence and invalid-config contracts."""
import json

import blend_defaults
import predict_universal_video as served
import pytest
from blend_defaults import load_defaults, set_default_mode


def test_default_cli_uses_persisted_user_selection(monkeypatch):
    for name in ("LAB_ACTION_MODEL", "DINO_BLEND_WEIGHT", "DINO_BLEND_TEMPERATURE", "DINO_REDOX_BG_ADAPTIVE"):
        monkeypatch.delenv(name, raising=False)
    args = served.build_parser().parse_args(["--video", "test.mp4", "--work-dir", "test", "--allowed", "weigh"])
    assert (args.action_model, args.blend_weight, args.blend_temperature, args.redox_bg_adaptive) == (
        "v3_dino_mstcn2", 0.58, 0.9, False)


def test_rollback_environment_and_explicit_cli_take_precedence(monkeypatch):
    monkeypatch.setenv("LAB_ACTION_MODEL", "v3")
    parser = served.build_parser()
    common = ["--video", "test.mp4", "--work-dir", "test", "--allowed", "weigh"]
    assert parser.parse_args(common).action_model == "v3"
    assert parser.parse_args([*common, "--action-model", "v3_dino_blend"]).action_model == "v3_dino_blend"


def test_persistent_rollback_and_restore_preserve_blend_settings(tmp_path):
    path = tmp_path / "defaults.json"
    path.write_text(json.dumps({"mode": "v3_dino_blend", "blend_weight": 0.58,
                                "temperature": 0.9, "redox_bg_adaptive": False}), encoding="utf-8")
    rolled_back = set_default_mode("v3", path)
    assert rolled_back.mode == "v3" and rolled_back.blend_weight == 0.58
    restored = set_default_mode("v3_dino_blend", path)
    assert restored.mode == "v3_dino_blend" and restored.temperature == 0.9


def test_failed_mode_replacement_preserves_live_configuration(tmp_path, monkeypatch):
    path = tmp_path / "defaults.json"
    original = json.dumps({"mode": "v3_dino_blend", "blend_weight": 0.58,
                           "temperature": 0.9, "redox_bg_adaptive": False})
    path.write_text(original, encoding="utf-8")

    def fail_replace(source, target):
        assert source.parent == target.parent
        assert json.loads(source.read_text(encoding="utf-8"))["mode"] == "v3"
        raise OSError("replacement denied")

    monkeypatch.setattr(blend_defaults.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement denied"):
        set_default_mode("v3", path)
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("field,value", [("mode", "unknown"), ("blend_weight", 1.1),
                                         ("blend_weight", True), ("temperature", 0),
                                         ("redox_bg_adaptive", "false")])
def test_invalid_default_config_fails_explicitly(tmp_path, field, value):
    settings = {"mode": "v3_dino_blend", "blend_weight": 0.58, "temperature": 0.9, "redox_bg_adaptive": False}
    settings[field] = value
    path = tmp_path / "defaults.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_defaults(path)
