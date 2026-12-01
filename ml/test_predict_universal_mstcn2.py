"""Tests for packaged MS-TCN++ model, v3_dino_mstcn2 inference, and LAB_ACTION_MODEL rollback."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

import blend_defaults
import postprocess_defaults
import predict_universal_video as served
from mstcn2_model import FrameFeatureStore


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_packaged_mstcn2_files_and_deployment_sha256():
    model_dir = ROOT / "backend/models/mstcn2-dino-hand-rgb"
    deployment_path = model_dir / "DEPLOYMENT.json"
    assert deployment_path.is_file()

    deployment = json.loads(deployment_path.read_text(encoding="utf-8"))
    assert deployment["model_id"] == "mstcn2-dino-hand-rgb"
    assert deployment["blend"]["mstcn2_blend_weight"] == pytest.approx(0.5)
    assert deployment["postprocess"] == {
        "profile": "mstcn2_calibrated",
        "smoothing_windows": 5,
        "background_bias": 0.0,
        "minimum_confidence": 0.4,
        "minimum_segment_seconds": 1.0,
    }
    assert "oof_step_cv" in deployment["metrics"]
    assert "holdout" in deployment["metrics"]
    assert "LAB_ACTION_MODEL=v3_dino_blend" in deployment["rollback"]["env_to_v3_dino_blend"]

    files = deployment["contents"]["mstcn2-dino-hand-rgb"]["files"]
    names = {entry["file"] for entry in files}
    expected_names = {"config.json", "selection.json", "postprocess_selection.json"}
    for idx in range(5):
        expected_names.add(f"member-{idx}.safetensors")
        expected_names.add(f"member-{idx}-normalization.npz")
    assert expected_names.issubset(names)

    for entry in files:
        file_path = model_dir / entry["file"]
        assert file_path.is_file(), f"Missing packaged file: {file_path}"
        assert file_path.stat().st_size == entry["bytes"]
        digest = _sha256(file_path)
        assert digest == entry["sha256_copy"]
        assert digest == entry["sha256_source"]
        assert entry["identical"] is True


def test_build_mstcn2_features_matches_frame_feature_store(tmp_path):
    rng = np.random.default_rng(42)
    frames = 25
    rgb = rng.normal(size=(frames, 1536)).astype(np.float32)
    dino_global = rng.normal(size=(frames, 1536)).astype(np.float32)
    dino_hand = rng.normal(size=(frames, 768)).astype(np.float32)
    hand_present = np.zeros(frames, dtype=bool)
    hand_present[3:15] = True

    npz_path = tmp_path / "sample.npz"
    np.savez_compressed(npz_path, **{"global": dino_global, "hand": dino_hand, "present": hand_present})

    store = FrameFeatureStore("dino_hand_rgb", tmp_path).register([{"id": "sample", "rgb": rgb}])
    expected = store.get(rgb)
    actual = served.build_mstcn2_features(rgb, dino_global, dino_hand, hand_present)

    assert actual.shape == (frames, 3841)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    # Non-present hand frames must be exactly 0; present channel at index 3840 must match hand_present
    assert np.all(actual[~hand_present, 1536:1536 + 768] == 0.0)
    np.testing.assert_array_equal(actual[:, -1], hand_present.astype(np.float32))


def test_mstcn2_5seed_inference_and_blend_validity():
    device = torch.device("cpu")
    members, actions, config = served.load_mstcn2_members(served.MSTCN2_MODEL_DIR, device)
    assert len(members) == 5
    assert len(actions) == 26
    assert config["arch"] == "mstcn2"
    for _, mean, std in members:
        assert len(mean) == 3841
        assert mean[-1] == 0.0
        assert std[-1] == 1.0

    rng = np.random.default_rng(7)
    frames = 20
    rgb = rng.normal(size=(frames, 1536)).astype(np.float32)
    dino_global = rng.normal(size=(frames, 1536)).astype(np.float32)
    dino_hand = rng.normal(size=(frames, 768)).astype(np.float32)
    hand_present = np.asarray([i % 2 == 0 for i in range(frames)], dtype=bool)
    times = served.window_times(frames)
    assert len(times) > 0

    p_mstcn2 = served.predict_mstcn2(rgb, dino_global, dino_hand, hand_present, times, members, device)
    assert p_mstcn2.shape == (len(times), len(actions))
    assert np.isfinite(p_mstcn2).all()
    assert (p_mstcn2 >= 0.0).all()
    np.testing.assert_allclose(p_mstcn2.sum(axis=1), 1.0, atol=1e-5)

    p_base = np.full_like(p_mstcn2, 1.0 / len(actions))
    blended = 0.5 * p_mstcn2 + 0.5 * p_base
    assert np.isfinite(blended).all()
    np.testing.assert_allclose(blended.sum(axis=1), 1.0, atol=1e-5)


def test_missing_mstcn2_dir_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="LAB_ACTION_MODEL=v3_dino_blend"):
        served.load_mstcn2_members(tmp_path / "does-not-exist", torch.device("cpu"))


def test_default_config_and_rollback_switches(monkeypatch, tmp_path):
    defaults = blend_defaults.load_defaults()
    assert defaults.mode == "v3_dino_mstcn2"
    assert defaults.fallback == "v3_dino_blend"
    assert defaults.mstcn2_blend_weight == pytest.approx(0.5)

    pp = postprocess_defaults.mstcn2_calibrated_params()
    assert (pp.smoothing_windows, pp.minimum_confidence, pp.minimum_segment_seconds) == (5, 0.4, 1.0)
    legacy = postprocess_defaults.legacy_params()
    assert (legacy.smoothing_windows, legacy.minimum_confidence, legacy.minimum_segment_seconds) == (5, 0.5, 2.0)

    for var in ("LAB_ACTION_MODEL", "MSTCN2_BLEND_WEIGHT", "DINO_BLEND_WEIGHT", "DINO_BLEND_TEMPERATURE"):
        monkeypatch.delenv(var, raising=False)
    common = ["--video", "dummy.mp4", "--work-dir", str(tmp_path), "--allowed", "weigh"]
    args_default = served.build_parser().parse_args(common)
    assert args_default.action_model == "v3_dino_mstcn2"
    assert args_default.mstcn2_blend_weight == pytest.approx(0.5)

    monkeypatch.setenv("MSTCN2_BLEND_WEIGHT", "0.35")
    assert served.build_parser().parse_args(common).mstcn2_blend_weight == pytest.approx(0.35)

    monkeypatch.setenv("LAB_ACTION_MODEL", "v3_dino_blend")
    assert served.build_parser().parse_args(common).action_model == "v3_dino_blend"

    monkeypatch.setenv("LAB_ACTION_MODEL", "v3")
    assert served.build_parser().parse_args(common).action_model == "v3"


def test_main_rollback_skips_mstcn2_and_uses_legacy_postprocess(monkeypatch, tmp_path):
    actions = ["background", "weigh"]
    times = np.asarray([1.2, 1.7, 2.2, 2.7, 3.2], dtype=np.float32)
    # Confidence 0.45 passes mstcn2_calibrated (0.40) and segment >=1.0s, but fails legacy (0.50)
    p_v3 = np.tile(np.asarray([[0.55, 0.45]], dtype=np.float32), (len(times), 1))
    p_dino = np.tile(np.asarray([[0.55, 0.45]], dtype=np.float32), (len(times), 1))

    mstcn2_loaded = {"called": False}

    def fake_load_mstcn2(*args, **kwargs):
        mstcn2_loaded["called"] = True
        raise AssertionError("load_mstcn2_members must not be called in rollback modes")

    monkeypatch.setattr(served, "load_members", lambda model_dir, device: ([], actions))
    monkeypatch.setattr(served, "encode_video", lambda video, device: np.zeros((20, 1536), dtype=np.float32))
    monkeypatch.setattr(served, "classify", lambda rgb, members, device: (p_v3, times))
    monkeypatch.setattr(served, "predict_dinov2_candidate", lambda *a, **kw: p_dino)
    monkeypatch.setattr(served, "load_mstcn2_members", fake_load_mstcn2)

    for rollback_mode in ("v3_dino_blend", "v3"):
        work_dir = tmp_path / rollback_mode
        monkeypatch.setenv("LAB_ACTION_MODEL", rollback_mode)
        monkeypatch.setattr(
            sys,
            "argv",
            ["predict_universal_video.py", "--video", "dummy.mp4", "--work-dir", str(work_dir), "--allowed", "weigh"],
        )
        served.main()
        assert mstcn2_loaded["called"] is False
        out = json.loads((work_dir / "observations.json").read_text(encoding="utf-8"))
        assert out["modelInfo"]["mode"] == rollback_mode
        assert out["modelInfo"]["postprocessProfile"] == "legacy"
        assert out["modelInfo"]["mstcn2BlendWeight"] == 0.0
        # Under legacy min_conf=0.50, 0.45 confidence yields 0 observations
        assert out["observations"] == []


def test_temporal_decoder_default_and_env_switch(monkeypatch, tmp_path):
    assert served.DEFAULT_TEMPORAL_DECODER == "threshold"
    monkeypatch.delenv("LAB_TEMPORAL_DECODER", raising=False)
    common = ["--video", "dummy.mp4", "--work-dir", str(tmp_path), "--allowed", "weigh"]
    assert served.build_parser().parse_args(common).temporal_decoder == "threshold"

    monkeypatch.setenv("LAB_TEMPORAL_DECODER", "viterbi")
    assert served.build_parser().parse_args(common).temporal_decoder == "viterbi"

    monkeypatch.setenv("LAB_TEMPORAL_DECODER", "threshold")
    assert served.build_parser().parse_args(common).temporal_decoder == "threshold"


def test_main_temporal_decoder_viterbi_and_threshold_fallback(monkeypatch, tmp_path):
    actions = ["background", "weigh", "stir_mix", "pour_transfer", "heat", "filter", "ph_paper", "solid_handling"]
    times = np.arange(1, 11, dtype=np.float32) * 0.5
    # Strong weigh segment (0.85) with a single-window heat noise spike at idx=4
    probs = np.full((len(times), len(actions)), 0.01, dtype=np.float32)
    probs[:, 1] = 0.85
    probs[:, 0] = 0.09
    probs[4, :] = 0.01
    probs[4, 4] = 0.70
    probs[4, 1] = 0.24

    fake_npz = tmp_path / "fake_dino.npz"
    np.savez_compressed(
        fake_npz,
        **{
            "global": np.zeros((20, 1536), dtype=np.float32),
            "hand": np.zeros((20, 768), dtype=np.float32),
            "present": np.ones(20, dtype=bool),
        },
    )

    monkeypatch.setattr(served, "load_members", lambda model_dir, device: ([], actions))
    monkeypatch.setattr(served, "encode_video", lambda video, device: np.zeros((20, 1536), dtype=np.float32))
    monkeypatch.setattr(served, "classify", lambda rgb, members, device: (probs, times))
    monkeypatch.setattr(served, "_resolve_dino_npz", lambda *a, **kw: fake_npz)
    monkeypatch.setattr(served, "predict_dinov2_from_features", lambda *a, **kw: probs)
    monkeypatch.setattr(served, "load_mstcn2_members", lambda *a, **kw: ([], actions, {}))
    monkeypatch.setattr(served, "predict_mstcn2", lambda *a, **kw: probs)
    monkeypatch.setenv("LAB_ACTION_MODEL", "v3_dino_mstcn2")

    alum_allowed = "weigh,stir_mix,pour_transfer,heat,filter,ph_paper,solid_handling"

    # 1. LAB_TEMPORAL_DECODER=viterbi with protocol resolved from allowed labels
    viterbi_dir = tmp_path / "viterbi"
    monkeypatch.setenv("LAB_TEMPORAL_DECODER", "viterbi")
    monkeypatch.setattr(
        sys,
        "argv",
        ["predict_universal_video.py", "--video", "dummy.mp4", "--work-dir", str(viterbi_dir), "--allowed", alum_allowed],
    )
    served.main()
    out_v = json.loads((viterbi_dir / "observations.json").read_text(encoding="utf-8"))
    assert out_v["modelInfo"]["temporalDecoder"] == "viterbi"
    assert out_v["modelInfo"]["viterbiParams"] == served.VITERBI_GATED_PARAMS
    assert len(out_v["observations"]) == 1
    assert out_v["observations"][0]["label"] == "weigh"

    # 2. Switch back to LAB_TEMPORAL_DECODER=threshold
    thresh_dir = tmp_path / "threshold"
    monkeypatch.setenv("LAB_TEMPORAL_DECODER", "threshold")
    monkeypatch.setattr(
        sys,
        "argv",
        ["predict_universal_video.py", "--video", "dummy.mp4", "--work-dir", str(thresh_dir), "--allowed", alum_allowed],
    )
    served.main()
    out_t = json.loads((thresh_dir / "observations.json").read_text(encoding="utf-8"))
    assert out_t["modelInfo"]["temporalDecoder"] == "threshold"
    assert "viterbiParams" not in out_t["modelInfo"]
    assert len(out_t["observations"]) >= 1

    # 3. LAB_TEMPORAL_DECODER=viterbi with unknown/custom allowed set safely falls back to threshold
    fallback_dir = tmp_path / "fallback"
    monkeypatch.setenv("LAB_TEMPORAL_DECODER", "viterbi")
    monkeypatch.setattr(
        sys,
        "argv",
        ["predict_universal_video.py", "--video", "dummy.mp4", "--work-dir", str(fallback_dir), "--allowed", "weigh"],
    )
    served.main()
    out_fb = json.loads((fallback_dir / "observations.json").read_text(encoding="utf-8"))
    assert out_fb["modelInfo"]["temporalDecoder"] == "threshold"
