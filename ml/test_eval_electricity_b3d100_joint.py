"""CPU tests for the joint benchmark. Training and model loading use test doubles."""

from copy import deepcopy
import json

import numpy as np
import pytest
import torch

import eval_electricity_b3d100_joint as joint


def test_mstcn2_directory_resolves_weight_and_validates_checkpoint(tmp_path):
    args = joint.build_parser().parse_args([])
    assert args.sim_weight == 0.35
    assert joint.resolve_mstcn2_dir(args.mstcn2_dir, args.sim_weight).name == "model-mstcn2-w035"
    directory = tmp_path / "model-mstcn2-w025"
    directory.mkdir()
    config = {
        "actions": joint.semantic.ACTIONS, "arch": "mstcn2", "feature_set": "dino_hand_rgb",
        "sim_weight": 0.25, "sim_videos": 100,
    }
    joint.round_data.write_json_atomic(directory / "config.json", config)
    assert joint.resolve_mstcn2_dir(tmp_path, 0.25) == directory
    assert joint.resolve_mstcn2_dir(directory, 0.25) == directory
    with pytest.raises(ValueError, match="sim_weight"):
        joint.resolve_mstcn2_dir(directory, 0.35)
    with pytest.raises(FileNotFoundError, match="member-0"):
        joint.load_mstcn2_config(directory, 0.25)
    for index in range(5):
        (directory / f"member-{index}.safetensors").touch()
        (directory / f"member-{index}-normalization.npz").touch()
    assert joint.load_mstcn2_config(directory, 0.25) == config


def test_heads_are_published_and_then_resumed(tmp_path, monkeypatch):
    calls = []
    members = {arm: [object()] * 5 for arm in ("rgb", "dino", "dinohand")}
    train_data = [{"id": "sim", "source": "sim"}]
    inputs = object()
    device = torch.device("cpu")
    manifest = {"sim_weight": 0.35}

    def train(videos, used_inputs, used_device, seeds, output, **options):
        assert (videos, used_inputs, used_device, seeds) == (train_data, inputs, device, 5)
        assert options == {"sim_sources": {"sim"}, "sim_weight": 0.35, "save_model_subdir": "heads"}
        for model, prefixes in (("universal-v3", ("member",)), ("dino-candidate", ("dino-member", "dinohand-member"))):
            folder = output / "heads" / model
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps({"actions": joint.semantic.ACTIONS}), encoding="utf8")
            for prefix in prefixes:
                for index in range(seeds):
                    (folder / f"{prefix}-{index}.safetensors").touch()
                    (folder / f"{prefix}-{index}-normalization.npz").touch()
        calls.append(output)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return members

    def make_inputs():
        return inputs

    monkeypatch.setattr(joint.round_data, "train_after_models", train)
    monkeypatch.setattr(joint.round_data, "load_members", lambda *_: (members["rgb"], joint.semantic.ACTIONS))
    monkeypatch.setattr(joint.round_data, "load_arm", lambda _, arm, __: members[arm])
    with pytest.raises(RuntimeError, match="interrupted"):
        joint.train_or_load_heads(tmp_path, manifest, train_data, make_inputs, device, {"sim"})
    assert not (tmp_path / "heads").exists()
    assert joint.train_or_load_heads(tmp_path, manifest, train_data, make_inputs, device, {"sim"}) == members
    assert joint.train_or_load_heads(tmp_path, manifest, train_data, make_inputs, device, {"sim"}) == members
    assert len(calls) == 2
    with pytest.raises(ValueError, match="manifest"):
        joint.train_or_load_heads(tmp_path, {"sim_weight": 0.25}, train_data, make_inputs, device, {"sim"})


def test_variants_blend_new_heads_and_reuse_candidate_tcn():
    video = {}
    calls = []

    def new_tcn(_):
        calls.append(True)
        return np.array([[0.4, 0.6]])

    variants = joint.make_variants(
        lambda _: np.array([[0.1, 0.9]]), lambda _: np.array([[0.7, 0.3]]),
        lambda _: np.array([[0.9, 0.1]]), new_tcn, deployed_blend=0.25,
    )
    expected = {
        "before_deployed_mstcn2": [0.30, 0.70], "after_heads_only": [0.70, 0.30],
        "after_mstcn2_only": [0.25, 0.75], "after_joint": [0.55, 0.45],
    }
    for name, probabilities in expected.items():
        np.testing.assert_allclose(variants[name](video), [probabilities])
    assert len(calls) == 2  # The inference predictor itself caches frame probabilities.


def test_public_and_sim_leakage_is_rejected():
    frozen_train = [{"id": "train", "source": "frozen-train"}]
    frozen_test = [{"id": "suite-a", "source": "held-source"}]
    new_train = [{"id": "new-train", "source": "held-source"}]
    with pytest.raises(ValueError, match="Held-out video sources"):
        joint.validate_isolation(frozen_train, frozen_test, new_train, [], [])
    sim = [{"id": "suite-a", "source": "sim"}]
    with pytest.raises(ValueError, match="overlaps existing video IDs"):
        joint.validate_isolation(frozen_train, frozen_test, [], [], sim)


def test_electricity_metrics_use_real_decoders_and_grounding():
    actions = joint.semantic.ACTIONS
    times = np.arange(1.2, 21.2, 0.5)
    labels = np.repeat([actions.index(a) for a in ("wire_connect", "adjust_instrument", "read_instrument")], [14, 13, 13])
    probabilities = np.eye(len(actions))[labels]
    video = {"id": "electricity", "labels": labels, "times": times, "rgb": np.zeros((106, 1))}
    for decoder in joint.make_decoders().values():
        report = joint.evaluate_electricity([video], [], lambda _: probabilities, decoder)["suite_a"]
        assert report["window_acc"] == pytest.approx(1)
        assert report["f1_micro"]["f1@0.25"]["f1"] == 1
        assert report["edit_score"] == 1
        assert report["time_grounded_step_metrics"]["grounded"]["recall"] == 1
        assert report["read_instrument_pred_seconds"] == pytest.approx(6.5)
        for action in ("wire_connect", "adjust_instrument", "read_instrument"):
            assert report["key_action_window_recalls"][action]["recall"] == 1


def test_global_acceptance_checks_every_metric_and_score_coverage():
    baseline = {
        "videos": 19, "total_steps": 78, "scored_video_ids": ["scored"],
        "metrics": dict.fromkeys(joint.GUARD_METRICS, 0.8),
    }
    assert joint.compare_guard(baseline, deepcopy(baseline))["passed"]
    for metric in joint.GUARD_METRICS:
        changed = deepcopy(baseline)
        changed["metrics"][metric] += 0.01 if metric == "mean_score_gap" else -0.01
        result = joint.compare_guard(baseline, changed)
        assert not result["passed"]
        assert not result["metrics"][metric]["passed"]
    missing = {**baseline, "scored_video_ids": []}
    assert not joint.compare_guard(baseline, missing)["passed"]
    with pytest.raises(ValueError, match="19 videos and 78"):
        joint.compare_guard(baseline, {**baseline, "total_steps": 77})


def test_stratified_real_ratio_allocates_exact_domain_shares_and_class_balance():
    default_args = joint.build_parser().parse_args([])
    assert default_args.stratified_real_ratio == 0.0
    assert default_args.real_only_stats is False
    parsed = joint.build_parser().parse_args(["--stratified-real-ratio", "0.65", "--real-only-stats"])
    assert parsed.stratified_real_ratio == pytest.approx(0.65)
    assert parsed.real_only_stats is True

    # Real domain: 3 classes with imbalanced source/window counts.
    real_y = np.array([0] * 12 + [1] * 3 + [0] * 5 + [2] * 7, dtype=np.int64)
    real_sources = np.array(["real_a"] * 15 + ["real_b"] * 12)
    # Sim domain: 400 sources dominating raw window count across 2 classes.
    sim_sources_list = [f"sim_{i:03d}" for i in range(400)]
    sim_y = np.concatenate([np.array([0, 0, 0, 1], dtype=np.int64) for _ in sim_sources_list])
    sim_sources = np.repeat(sim_sources_list, 4)

    y = np.concatenate([real_y, sim_y])
    sources = np.concatenate([real_sources, sim_sources])
    sim_set = set(sim_sources_list)
    is_sim = np.isin(sources, sim_sources_list)
    is_real = ~is_sim

    with joint.round_data.fast_balanced_weights(
        sim_sources=sim_set, sim_weight=0.35, stratified_real_ratio=0.65,
    ):
        weights = joint.round_data.tua.balanced_weights(y, sources)

    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert weights[is_real].sum() == pytest.approx(0.65, abs=1e-12)
    assert weights[is_sim].sum() == pytest.approx(0.35, abs=1e-12)
    for cls in (0, 1, 2):
        assert weights[is_real & (y == cls)].sum() == pytest.approx(0.65 / 3, abs=1e-12)
    for cls in (0, 1):
        assert weights[is_sim & (y == cls)].sum() == pytest.approx(0.35 / 2, abs=1e-12)

    for bad_ratio in (-0.1, 1.2, float("nan")):
        with pytest.raises(ValueError, match="stratified_real_ratio"):
            joint.round_data._fast_balanced_weights(
                y, sources, sim_sources=sim_set, stratified_real_ratio=bad_ratio,
            )


def test_real_only_stats_ignores_sim_windows_for_normalization(monkeypatch):
    tua = joint.round_data.tua
    monkeypatch.setattr(tua, "EPOCHS", 1)
    rng = np.random.default_rng(123)
    x_real = rng.normal(loc=2.0, scale=0.5, size=(24, 6)).astype(np.float32)
    y_real = np.tile(np.arange(3, dtype=np.int64), 8)
    s_real = np.array(["real_0"] * 12 + ["real_1"] * 12)

    x_sim_a = rng.normal(loc=500.0, scale=40.0, size=(80, 6)).astype(np.float32)
    x_sim_b = rng.normal(loc=-900.0, scale=120.0, size=(80, 6)).astype(np.float32)
    y_sim = np.tile(np.arange(2, dtype=np.int64), 40)
    s_sim = np.array([f"sim_{i % 10}" for i in range(80)])

    classes = {"semantic": 3}
    groups_a = {
        "semantic": {
            "x": np.concatenate([x_real, x_sim_a]),
            "y": np.concatenate([y_real, y_sim]),
            "sources": np.concatenate([s_real, s_sim]),
        }
    }
    groups_b = {
        "semantic": {
            "x": np.concatenate([x_real, x_sim_b]),
            "y": np.concatenate([y_real, y_sim]),
            "sources": np.concatenate([s_real, s_sim]),
        }
    }
    sim_set = set(s_sim.tolist())
    device = torch.device("cpu")

    _, mean_a, std_a = tua.fit(groups_a, classes, device, seed=7, stats_exclude_sources=sim_set)
    _, mean_b, std_b = tua.fit(groups_b, classes, device, seed=7, stats_exclude_sources=sim_set)
    _, mean_all, std_all = tua.fit(groups_a, classes, device, seed=7)

    np.testing.assert_allclose(mean_a, x_real.mean(0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(std_a, x_real.std(0) + 1e-6, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(mean_a, mean_b)
    np.testing.assert_array_equal(std_a, std_b)
    assert not np.allclose(mean_all, mean_a)
    assert not np.allclose(std_all, std_a)


def test_train_or_load_heads_forwards_stratified_and_real_only_options(tmp_path, monkeypatch):
    captured = {}
    members = {arm: [object()] * 5 for arm in ("rgb", "dino", "dinohand")}
    train_data = [{"id": "sim", "source": "sim"}]
    device = torch.device("cpu")
    manifest = {"sim_weight": 0.35, "stratified_real_ratio": 0.65, "real_only_stats": True}

    def train(videos, used_inputs, used_device, seeds, output, **options):
        captured.update(options)
        for model, prefixes in (("universal-v3", ("member",)), ("dino-candidate", ("dino-member", "dinohand-member"))):
            folder = output / "heads" / model
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps({"actions": joint.semantic.ACTIONS}), encoding="utf8")
            for prefix in prefixes:
                for index in range(seeds):
                    (folder / f"{prefix}-{index}.safetensors").touch()
                    (folder / f"{prefix}-{index}-normalization.npz").touch()
        return members

    monkeypatch.setattr(joint.round_data, "train_after_models", train)
    monkeypatch.setattr(joint.round_data, "load_members", lambda *_: (members["rgb"], joint.semantic.ACTIONS))
    monkeypatch.setattr(joint.round_data, "load_arm", lambda _, arm, __: members[arm])

    joint.train_or_load_heads(tmp_path, manifest, train_data, lambda: object(), device, {"sim"})
    assert captured == {
        "sim_sources": {"sim"},
        "sim_weight": 0.35,
        "stratified_real_ratio": 0.65,
        "real_only_stats": True,
        "save_model_subdir": "heads",
    }


def _make_valid_mstcn2_dir(directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    joint.round_data.write_json_atomic(directory / "config.json", config)
    for index in range(joint.SEEDS):
        (directory / f"member-{index}.safetensors").touch()
        (directory / f"member-{index}-normalization.npz").touch()
    return directory


def test_sim_count_400_scale_and_sim_video_ids_validation(tmp_path):
    default_args = joint.build_parser().parse_args([])
    assert default_args.sim_count == 0
    assert joint.resolve_expected_sim_count(default_args.sim_count, 400) == 400
    explicit_args = joint.build_parser().parse_args(["--sim-count", "400"])
    assert explicit_args.sim_count == 400
    assert joint.resolve_expected_sim_count(explicit_args.sim_count, 400) == 400

    sim_ids = [f"elec_b3d_{i:04d}" for i in range(400)]
    config = {
        "actions": joint.semantic.ACTIONS,
        "arch": "mstcn2",
        "feature_set": "dino_hand_rgb",
        "sim_weight": 0.35,
        "sim_videos": 400,
        "sim_video_ids": sim_ids,
        "stratified_real_ratio": 0.65,
        "real_only_stats": True,
    }
    directory = _make_valid_mstcn2_dir(tmp_path / "model-mstcn2-w035", config)
    loaded = joint.load_mstcn2_config(
        directory,
        0.35,
        expected_sim_count=400,
        expected_sim_video_ids=list(reversed(sim_ids)),
        stratified_real_ratio=0.65,
        real_only_stats=True,
    )
    assert loaded["sim_videos"] == 400

    with pytest.raises(ValueError, match="sim_video_ids mismatch"):
        joint.load_mstcn2_config(
            directory,
            0.35,
            expected_sim_count=400,
            expected_sim_video_ids=sim_ids[:-1] + ["elec_b3d_other"],
            stratified_real_ratio=0.65,
            real_only_stats=True,
        )
    with pytest.raises(ValueError, match="sim_videos=100"):
        joint.load_mstcn2_config(directory, 0.35, expected_sim_count=100)


def test_candidate_mstcn2_rejects_mismatched_stratified_or_real_only_config(tmp_path):
    legacy_config = {
        "actions": joint.semantic.ACTIONS,
        "arch": "mstcn2",
        "feature_set": "dino_hand_rgb",
        "sim_weight": 0.35,
        "sim_videos": 400,
    }
    legacy_dir = _make_valid_mstcn2_dir(tmp_path / "legacy", legacy_config)
    # Default CLI (0.0, False) accepts legacy model without those keys.
    assert joint.load_mstcn2_config(
        legacy_dir, 0.35, expected_sim_count=400, stratified_real_ratio=0.0, real_only_stats=False
    )["sim_videos"] == 400
    # Stratified CLI rejects legacy non-stratified model.
    with pytest.raises(ValueError, match="stratified_real_ratio"):
        joint.load_mstcn2_config(
            legacy_dir, 0.35, expected_sim_count=400, stratified_real_ratio=0.65, real_only_stats=False
        )
    # Real-only-stats CLI rejects legacy model.
    with pytest.raises(ValueError, match="real_only_stats"):
        joint.load_mstcn2_config(
            legacy_dir, 0.35, expected_sim_count=400, stratified_real_ratio=0.0, real_only_stats=True
        )

    stratified_dir = _make_valid_mstcn2_dir(
        tmp_path / "stratified",
        {**legacy_config, "stratified_real_ratio": 0.65, "real_only_stats": True},
    )
    with pytest.raises(ValueError, match="stratified_real_ratio"):
        joint.load_mstcn2_config(
            stratified_dir, 0.35, expected_sim_count=400, stratified_real_ratio=0.5, real_only_stats=True
        )
    with pytest.raises(ValueError, match="real_only_stats"):
        joint.load_mstcn2_config(
            stratified_dir, 0.35, expected_sim_count=400, stratified_real_ratio=0.65, real_only_stats=False
        )


def test_fixed_steps_overrides_dataset_scaled_steps_and_head_manifest(tmp_path, monkeypatch):
    tua = joint.round_data.tua
    rng = np.random.default_rng(42)
    # 512 samples -> default steps = 30 * (512 // 128) = 120; fixed_steps=5 should run exactly 5 optimizer steps.
    x = rng.normal(size=(512, 4)).astype(np.float32)
    y = np.tile(np.arange(3, dtype=np.int64), 171)[:512]
    sources = np.array([f"src_{i % 4}" for i in range(512)])
    groups = {"semantic": {"x": x, "y": y, "sources": sources}}
    classes = {"semantic": 3}

    step_count = 0
    orig_step = torch.optim.AdamW.step

    def counting_step(self, *args, **kwargs):
        nonlocal step_count
        step_count += 1
        return orig_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", counting_step)
    tua.fit(groups, classes, torch.device("cpu"), seed=11, fixed_steps=5)
    assert step_count == 5

    for bad_steps in (0, -3, True):
        with pytest.raises(ValueError, match="fixed_steps"):
            tua.fit(groups, classes, torch.device("cpu"), seed=11, fixed_steps=bad_steps)

    # Verify --head-steps is recorded in head_manifest and forwarded as fixed_steps.
    dino_dir = tmp_path / "dino"
    dino_dir.mkdir()
    (dino_dir / "v1.npz").write_bytes(b"fake")
    video = {
        "id": "v1",
        "source": "real_0",
        "rgb": np.zeros((4, 2), dtype=np.float32),
        "labels": np.zeros(4, dtype=np.int64),
        "times": np.arange(4, dtype=np.float32),
    }
    args_default = joint.build_parser().parse_args([])
    args_fixed = joint.build_parser().parse_args(["--head-steps", "250"])
    manifest_default = joint.head_manifest(args_default, [([video], dino_dir)])
    manifest_fixed = joint.head_manifest(args_fixed, [([video], dino_dir)])
    assert "head_steps" not in manifest_default
    assert manifest_fixed["head_steps"] == 250
    assert manifest_fixed != manifest_default

    captured = {}
    members = {arm: [object()] * 5 for arm in ("rgb", "dino", "dinohand")}

    def fake_train(videos, used_inputs, used_device, seeds, output, **options):
        captured.update(options)
        for model, prefixes in (("universal-v3", ("member",)), ("dino-candidate", ("dino-member", "dinohand-member"))):
            folder = output / "heads" / model
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps({"actions": joint.semantic.ACTIONS}), encoding="utf8")
            for prefix in prefixes:
                for index in range(seeds):
                    (folder / f"{prefix}-{index}.safetensors").touch()
                    (folder / f"{prefix}-{index}-normalization.npz").touch()
        return members

    monkeypatch.setattr(joint.round_data, "train_after_models", fake_train)
    monkeypatch.setattr(joint.round_data, "load_members", lambda *_: (members["rgb"], joint.semantic.ACTIONS))
    monkeypatch.setattr(joint.round_data, "load_arm", lambda _, arm, __: members[arm])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    joint.train_or_load_heads(out_dir, manifest_fixed, [video], lambda: object(), torch.device("cpu"), {"sim"})
    assert captured["fixed_steps"] == 250


def test_sim_weight_zero_overrides_stratified_real_ratio():
    real_y = np.array([0] * 10 + [1] * 4 + [2] * 6, dtype=np.int64)
    real_sources = np.array(["real_a"] * 10 + ["real_b"] * 10)
    sim_y = np.array([0, 1] * 25, dtype=np.int64)
    sim_sources = np.array([f"sim_{i % 5}" for i in range(50)])

    y = np.concatenate([real_y, sim_y])
    sources = np.concatenate([real_sources, sim_sources])
    sim_set = set(sim_sources.tolist())
    is_sim = np.isin(sources, list(sim_set))
    is_real = ~is_sim

    with joint.round_data.fast_balanced_weights(
        sim_sources=sim_set, sim_weight=0.0, stratified_real_ratio=0.65,
    ):
        weights = joint.round_data.tua.balanced_weights(y, sources)

    assert np.all(weights[is_sim] == 0.0)
    assert weights[is_real].sum() == pytest.approx(1.0, abs=1e-12)
    for cls in (0, 1, 2):
        assert weights[is_real & (y == cls)].sum() == pytest.approx(1.0 / 3, abs=1e-12)

    with pytest.raises(ValueError, match="Total sample weight is zero"):
        joint.round_data._fast_balanced_weights(
            sim_y, sim_sources, sim_sources=sim_set, sim_weight=0.0, stratified_real_ratio=0.65,
        )
