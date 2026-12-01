"""Lightweight CPU-only unit tests for ml/run_electricity_b3d100_mstcn2.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

import run_electricity_b3d100_mstcn2 as runner
from mstcn2_model import FrameFeatureStore
import train_universal_semantic_model as semantic


def _make_sim_video_dir(
    root: Path,
    vid: str,
    *,
    num_frames: int = 4,
    with_info: bool = True,
    with_boxes: bool = True,
) -> Path:
    vdir = root / vid
    frames_dir = vdir / "frames_5fps"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for i in range(num_frames):
        (frames_dir / f"frame_{i:06d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    (vdir / "action_segments.csv").write_text(
        "segment_id,start_s,end_s,start_frame,end_frame,step_label,action_label\n"
        "1,0.0,2.0,0,3,wire_connect,wire_connect\n",
        encoding="utf-8",
    )
    if with_info:
        (vdir / "info.json").write_text(
            json.dumps({"id": vid, "frames": num_frames, "fps": 5}),
            encoding="utf-8",
        )
    if with_boxes:
        boxes = [
            [0.2, 0.3, 0.6, 0.7] if i % 2 == 0 else [float("nan")] * 4
            for i in range(num_frames)
        ]
        (vdir / "hand_boxes.json").write_text(json.dumps(boxes), encoding="utf-8")
    return vdir


def test_scan_complete_sim_videos_and_frames_csv(tmp_path: Path) -> None:
    _make_sim_video_dir(tmp_path, "elec_b3d000", num_frames=3, with_info=True)
    _make_sim_video_dir(tmp_path, "elec_b3d001", num_frames=3, with_info=False)  # rendering in progress
    _make_sim_video_dir(tmp_path, "elec_b3d002", num_frames=3, with_info=True)
    (tmp_path / "other_dir").mkdir()

    complete, skipped = runner.scan_complete_sim_videos(tmp_path)
    assert [c["video_id"] for c in complete] == ["elec_b3d000", "elec_b3d002"]
    assert skipped == ["elec_b3d001"]

    csv_path = runner.update_frames_csv(tmp_path, complete)
    assert csv_path == tmp_path / "frames.csv"
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["video_id"] == "elec_b3d000"
    assert Path(rows[0]["frames_dir"]) == (tmp_path / "elec_b3d000/frames_5fps").resolve()
    assert rows[1]["video_id"] == "elec_b3d002"


def test_load_gt_hand_boxes_json_formats_and_validation(tmp_path: Path) -> None:
    json_path = tmp_path / "hand_boxes.json"
    raw = [
        [0.1, 0.2, 0.5, 0.8],
        [float("nan"), float("nan"), float("nan"), float("nan")],
        None,
        [-0.2, 0.1, 1.3, 0.9],  # clipped to [0, 1]
        [0.6, 0.4, 0.5, 0.8],  # degenerate x1 <= x0 -> NaN
    ]
    json_path.write_text(json.dumps(raw), encoding="utf-8")

    arr = runner.load_gt_hand_boxes_json(json_path, expected_frames=5)
    assert arr.shape == (5, 4)
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr[0], [0.1, 0.2, 0.5, 0.8], atol=1e-6)
    assert np.isnan(arr[1]).all()
    assert np.isnan(arr[2]).all()
    np.testing.assert_allclose(arr[3], [0.0, 0.1, 1.0, 0.9], atol=1e-6)
    assert np.isnan(arr[4]).all()

    # Dict wrapper format
    dict_path = tmp_path / "hand_boxes_dict.json"
    dict_path.write_text(json.dumps({"boxes": [[0.2, 0.2, 0.4, 0.4]]}), encoding="utf-8")
    arr_dict = runner.load_gt_hand_boxes_json(dict_path, expected_frames=1)
    assert arr_dict.shape == (1, 4)

    with pytest.raises(ValueError, match="Frame count mismatch"):
        runner.load_gt_hand_boxes_json(json_path, expected_frames=4)


def test_stage1_gt_json_resumable_skip(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    feat_dir = tmp_path / "features"
    _make_sim_video_dir(sim_dir, "elec_b3d000", num_frames=4, with_info=True)
    _make_sim_video_dir(sim_dir, "elec_b3d001", num_frames=4, with_info=True)

    stats1 = runner.stage1_extract_features(
        sim_dir,
        feat_dir,
        hand_backend="gt_json",
        device=torch.device("cpu"),
        extract_rgb=False,
        extract_boxes=True,
        extract_dino=False,
    )
    assert stats1["complete_videos"] == 2
    assert stats1["boxes_extracted"] == 2
    assert stats1["boxes_skipped"] == 0
    loaded = np.load(feat_dir / "boxes/elec_b3d000.npy")
    assert loaded.shape == (4, 4)
    assert loaded.dtype == np.float32

    # Second run must skip existing box files
    stats2 = runner.stage1_extract_features(
        sim_dir,
        feat_dir,
        hand_backend="gt_json",
        device=torch.device("cpu"),
        extract_rgb=False,
        extract_boxes=True,
        extract_dino=False,
    )
    assert stats2["boxes_extracted"] == 0
    assert stats2["boxes_skipped"] == 2


def test_sim_foreground_segmentation_loss_masks_background_and_scales_weight() -> None:
    torch.manual_seed(0)
    num_classes = 6
    weight = torch.ones(num_classes, dtype=torch.float32)
    target_sim = torch.tensor([[1, 2, 0, 3, -1]], dtype=torch.long)

    # 1) Sim sample: background logit (index 0) must receive ZERO gradient.
    logits_sim = torch.randn(1, num_classes, 5, requires_grad=True)
    loss_025 = runner.sim_foreground_segmentation_loss(
        [logits_sim], target_sim, weight, is_sim=True, sim_weight=0.25, background_index=0
    )
    loss_025.backward()
    assert logits_sim.grad is not None
    assert torch.all(logits_sim.grad[:, 0, :] == 0.0)
    assert logits_sim.grad[:, 1:, :].abs().sum().item() > 0.0

    # 2) Linear scaling with sim_weight
    logits_sim2 = logits_sim.detach().clone().requires_grad_(True)
    loss_050 = runner.sim_foreground_segmentation_loss(
        [logits_sim2], target_sim, weight, is_sim=True, sim_weight=0.50, background_index=0
    )
    assert torch.isclose(loss_050, loss_025.detach() * 2.0, rtol=1e-5, atol=1e-6)

    # 3) sim_weight=0 returns exact zero
    loss_zero = runner.sim_foreground_segmentation_loss(
        [logits_sim2], target_sim, weight, is_sim=True, sim_weight=0.0, background_index=0
    )
    assert float(loss_zero.item()) == 0.0

    # 4) All-background sim crop stays finite (no NaN)
    all_bg_target = torch.zeros((1, 5), dtype=torch.long)
    loss_all_bg = runner.sim_foreground_segmentation_loss(
        [logits_sim2], all_bg_target, weight, is_sim=True, sim_weight=0.25, background_index=0
    )
    assert torch.isfinite(loss_all_bg)

    # 5) Real sample: background logit DOES receive non-zero gradient.
    logits_real = logits_sim.detach().clone().requires_grad_(True)
    loss_real = runner.sim_foreground_segmentation_loss(
        [logits_real], target_sim, weight, is_sim=False, sim_weight=0.25, background_index=0
    )
    loss_real.backward()
    assert logits_real.grad is not None
    assert logits_real.grad[:, 0, :].abs().sum().item() > 0.0


def test_parse_sim_weights() -> None:
    assert runner.parse_sim_weights(0.25, None) == [0.25]
    assert runner.parse_sim_weights(0.25, "0.25, 0.35, 0.25") == [0.25, 0.35]
    assert runner.sim_weight_tag(0.25) == "w025"
    assert runner.sim_weight_tag(0.35) == "w035"
    with pytest.raises(ValueError):
        runner.parse_sim_weights(-0.1, None)


def test_evaluate_suite_time_grounded_and_report_format() -> None:
    actions = list(semantic.ACTIONS)
    idx_wire = actions.index("wire_connect")
    idx_adj = actions.index("adjust_instrument")
    idx_read = actions.index("read_instrument")
    idx_bg = actions.index("background")

    # 0.5s stride, 40 windows (0.5s .. 20.0s)
    times = np.arange(0.5, 20.5, 0.5, dtype=np.float64)
    labels = np.full(len(times), idx_bg, dtype=np.int64)
    labels[2:12] = idx_wire      # 5.0s
    labels[14:24] = idx_adj      # 5.0s
    labels[26:36] = idx_read     # 5.0s

    video = {"id": "BV1do4y1f7vu", "times": times, "labels": labels, "rgb": np.zeros((100, 4), np.float32)}

    def perfect_probs(v: dict) -> np.ndarray:
        p = np.full((len(v["times"]), len(actions)), 1e-4, dtype=np.float32)
        for i, c in enumerate(v["labels"]):
            p[i, c] = 0.99
        return p

    def simple_postprocess(probs: np.ndarray, t: np.ndarray, _allowed: list[str]):
        states = probs.argmax(1).astype(np.int64)
        segs = runner.tve.labels_to_segments(states, t, actions, min_segment_seconds=1.0)
        return segs, states

    suite = runner.evaluate_suite_time_grounded(
        "suite_a_bv1do4y1f7vu",
        [video],
        actions=actions,
        predict_probs=perfect_probs,
        postprocess_fn=simple_postprocess,
        experiment="electricity",
    )

    assert suite["window_acc"] == pytest.approx(1.0)
    assert suite["edit_score"] == pytest.approx(1.0)
    for key in ("f1@0.10", "f1@0.25", "f1@0.50"):
        assert suite["f1_micro"][key]["f1"] == pytest.approx(1.0)
        assert suite["f1_macro"][key] == pytest.approx(1.0)
    assert suite["time_grounded_step_metrics"]["grounded"]["wrong_time_hits"] == 0
    assert suite["time_grounded_step_metrics"]["grounded"]["recall"] == pytest.approx(1.0)
    for act in ("wire_connect", "adjust_instrument", "read_instrument"):
        assert suite["key_action_window_recalls"][act]["recall"] == pytest.approx(1.0)
    assert suite["read_instrument_pred_seconds"] == pytest.approx(5.0)
    assert suite["read_instrument_inflation_mitigated"] is True
    assert suite["read_instrument_vs_138_5s_delta"] == pytest.approx(5.0 - 138.5)

    payload = runner.build_report_payload(
        stage1_stats={"complete_videos": 100},
        sim_weights=[0.25],
        datasets_info={"sim_complete_videos": ["elec_b3d000"]},
        variants={"after_mstcn2_w025": {"suite_a": suite, "suite_b": suite}},
        config={"hidden": 128},
        device="cpu",
        elapsed_seconds=1.23,
    )
    assert payload["schema_version"] == 1
    assert "after_mstcn2_w025" in payload["variants"]


def test_train_or_resume_mstcn2_ensemble_cpu_smoke(tmp_path: Path) -> None:
    dino_dir = tmp_path / "dino"
    dino_dir.mkdir()
    model_dir = tmp_path / "model"

    # Build 2 tiny synthetic videos: 1 real (with background) + 1 sim (foreground only)
    videos = []
    for vid, labels in (("real_0", [0, 1, 2, 0]), ("elec_b3d000", [1, 2, 3, 1])):
        rgb = np.random.default_rng(1).normal(size=(20, 8)).astype(np.float32)
        np.savez_compressed(
            dino_dir / f"{vid}.npz",
            **{
                "global": np.random.default_rng(2).normal(size=(20, 8)).astype(np.float32),
                "hand": np.random.default_rng(3).normal(size=(20, 4)).astype(np.float32),
                "present": np.ones(20, dtype=bool),
            },
        )
        videos.append(
            {
                "id": vid,
                "source": vid,
                "rgb": rgb,
                "times": np.asarray([1.0, 1.5, 2.0, 2.5], dtype=np.float64),
                "labels": np.asarray(labels, dtype=np.int64),
            }
        )

    store = FrameFeatureStore("dino_hand_rgb", dino_dir)
    runner.register_videos_with_dino_dir(store, videos, dino_dir, require_dino_path=True)

    cfg = {"hidden": 8, "layers": 2, "stages": 1, "dropout": 0.1}
    actions = ["background", "wire_connect", "adjust_instrument", "read_instrument"]

    members1 = runner.train_or_resume_mstcn2_ensemble(
        videos,
        actions=actions,
        config=cfg,
        feature_set="dino_hand_rgb",
        blend=0.5,
        feature_store=store,
        sim_ids={"elec_b3d000"},
        sim_weight=0.25,
        seeds=1,
        train_steps=2,
        model_dir=model_dir,
        device=torch.device("cpu"),
    )
    assert len(members1) == 1
    assert (model_dir / "member-0.safetensors").is_file()
    assert (model_dir / "member-0-normalization.npz").is_file()
    assert (model_dir / "config.json").is_file()

    # Resume must reload identical weights
    members2 = runner.train_or_resume_mstcn2_ensemble(
        videos,
        actions=actions,
        config=cfg,
        feature_set="dino_hand_rgb",
        blend=0.5,
        feature_store=store,
        sim_ids={"elec_b3d000"},
        sim_weight=0.25,
        seeds=1,
        train_steps=2,
        model_dir=model_dir,
        device=torch.device("cpu"),
    )
    for (k1, v1), (k2, v2) in zip(
        members1[0][0].state_dict().items(), members2[0][0].state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_evaluate_suite_time_grounded_with_served_grid_aligns_0_1s_gt() -> None:
    """Verify 0.1s GT holdout grid is evaluated on 0.5s served_times without segment shift/inflation."""
    import postprocess_defaults
    import predict_universal_video as served

    actions = list(semantic.ACTIONS)
    idx_wire = actions.index("wire_connect")
    idx_adj = actions.index("adjust_instrument")
    idx_read = actions.index("read_instrument")
    idx_bg = actions.index("background")

    # 25s video at 5fps -> 125 frames; GT at 0.1s stride (matching holdout stride=1)
    rgb = np.zeros((125, 4), np.float32)
    gt_times = np.round(np.arange(1.1, 24.5, 0.1, dtype=np.float64), 2)
    gt_labels = np.full(len(gt_times), idx_bg, dtype=np.int64)
    gt_labels[(gt_times >= 2.0) & (gt_times < 8.0)] = idx_wire
    gt_labels[(gt_times >= 10.0) & (gt_times < 16.0)] = idx_adj
    gt_labels[(gt_times >= 18.0) & (gt_times < 23.0)] = idx_read
    video = {"id": "BV1do4y1f7vu", "times": gt_times, "labels": gt_labels, "rgb": rgb}

    seen_pred_times: list[np.ndarray] = []

    def oracle_on_pred_times(v: dict) -> np.ndarray:
        t = v["times"]
        seen_pred_times.append(t)
        p = np.full((len(t), len(actions)), 1e-4, dtype=np.float32)
        for i, ts in enumerate(t):
            if 2.0 <= ts < 8.0:
                p[i, idx_wire] = 0.99
            elif 10.0 <= ts < 16.0:
                p[i, idx_adj] = 0.99
            elif 18.0 <= ts < 23.0:
                p[i, idx_read] = 0.99
            else:
                p[i, idx_bg] = 0.99
        return p

    pp = runner.make_served_postprocess_fn(actions, postprocess_defaults.mstcn2_calibrated_params())
    suite = runner.evaluate_suite_time_grounded(
        "suite_a_bv1do4y1f7vu",
        [video],
        actions=actions,
        predict_probs=oracle_on_pred_times,
        postprocess_fn=pp,
        experiment="electricity",
        pred_times_fn=lambda v: served.window_times(len(v["rgb"])).astype(np.float64),
    )

    assert len(seen_pred_times) == 1
    assert runner.tve.stride_of(seen_pred_times[0]) == pytest.approx(0.5)
    assert suite["f1_micro"]["f1@0.50"]["f1"] == pytest.approx(1.0)
    assert suite["time_grounded_step_metrics"]["grounded"]["wrong_time_hits"] == 0
    assert suite["read_instrument_pred_seconds"] == pytest.approx(5.0, abs=0.6)


def test_sim_foreground_loss_non_zero_background_index_and_zero_sim_weight(tmp_path: Path) -> None:
    """Verify background_index is resolved dynamically from actions and sim_weight=0 excludes sim."""
    torch.manual_seed(0)
    num_classes = 4
    bg_idx = 2
    weight = torch.ones(num_classes, dtype=torch.float32)
    target = torch.tensor([[0, 1, bg_idx, 3, -1]], dtype=torch.long)
    logits = torch.randn(1, num_classes, 5, requires_grad=True)

    loss = runner.sim_foreground_segmentation_loss(
        [logits], target, weight, is_sim=True, sim_weight=0.25, background_index=bg_idx
    )
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[:, bg_idx, :] == 0.0)
    assert logits.grad[:, [0, 1, 3], :].abs().sum().item() > 0.0

    # sim_weight=0.0 must still train cleanly on real videos without sampling sim videos
    dino_dir = tmp_path / "dino"
    dino_dir.mkdir()
    videos = []
    for vid, labels in (("real_0", [2, 0, 1, 3]), ("elec_b3d000", [0, 1, 3, 0])):
        rgb = np.random.default_rng(1).normal(size=(20, 8)).astype(np.float32)
        np.savez_compressed(
            dino_dir / f"{vid}.npz",
            **{
                "global": np.random.default_rng(2).normal(size=(20, 8)).astype(np.float32),
                "hand": np.random.default_rng(3).normal(size=(20, 4)).astype(np.float32),
                "present": np.ones(20, dtype=bool),
            },
        )
        videos.append(
            {
                "id": vid,
                "source": vid,
                "rgb": rgb,
                "times": np.asarray([1.0, 1.5, 2.0, 2.5], dtype=np.float64),
                "labels": np.asarray(labels, dtype=np.int64),
            }
        )
    store = FrameFeatureStore("dino_hand_rgb", dino_dir)
    runner.register_videos_with_dino_dir(store, videos, dino_dir, require_dino_path=True)
    actions = ["wire_connect", "adjust_instrument", "background", "read_instrument"]
    members = runner.train_or_resume_mstcn2_ensemble(
        videos,
        actions=actions,
        config={"hidden": 8, "layers": 2, "stages": 1, "dropout": 0.1},
        feature_set="dino_hand_rgb",
        blend=0.5,
        feature_store=store,
        sim_ids={"elec_b3d000"},
        sim_weight=0.0,
        seeds=1,
        train_steps=2,
        model_dir=tmp_path / "model_w0",
        device=torch.device("cpu"),
    )
    assert len(members) == 1


def test_stratified_sampling_five_step_cycle_exact_13_to_7() -> None:
    """Verify --stratified-real-ratio=0.65 yields exact 13 real : 7 sim per 5-step cycle."""
    default_args = runner.build_parser().parse_args([])
    assert default_args.stratified_real_ratio == 0.0
    assert default_args.real_only_stats is False

    custom_args = runner.build_parser().parse_args(["--stratified-real-ratio", "0.65", "--real-only-stats"])
    assert custom_args.stratified_real_ratio == pytest.approx(0.65)
    assert custom_args.real_only_stats is True

    # Simulate 80 real videos + 400 sim videos (real would be diluted to 16.7% under uniform sampling).
    real_active = list(range(80))
    sim_active = list(range(80, 480))
    active_indices = real_active + sim_active
    real_set = set(real_active)
    sim_set = set(sim_active)

    rng = np.random.default_rng(20261126)
    total_real = 0
    total_sim = 0
    for cycle in range(20):
        cycle_real = 0
        cycle_sim = 0
        for offset in range(5):
            step = cycle * 5 + offset
            n_real, n_sim = runner.stratified_step_counts(step, runner.VIDEOS_PER_STEP, 0.65)
            assert n_real + n_sim == runner.VIDEOS_PER_STEP

            chosen = runner.sample_training_batch(
                rng,
                active_indices=active_indices,
                real_active=real_active,
                sim_active=sim_active,
                step=step,
                batch_size=runner.VIDEOS_PER_STEP,
                stratified_real_ratio=0.65,
            )
            assert len(chosen) == runner.VIDEOS_PER_STEP
            step_real = sum(1 for idx in chosen if int(idx) in real_set)
            step_sim = sum(1 for idx in chosen if int(idx) in sim_set)
            assert step_real == n_real
            assert step_sim == n_sim
            cycle_real += step_real
            cycle_sim += step_sim
        assert cycle_real == 13
        assert cycle_sim == 7
        total_real += cycle_real
        total_sim += cycle_sim

    assert total_real == 260
    assert total_sim == 140
    assert total_real / (total_real + total_sim) == pytest.approx(0.65)

    with pytest.raises(ValueError):
        runner.stratified_step_counts(0, runner.VIDEOS_PER_STEP, -0.1)
    with pytest.raises(ValueError):
        runner.stratified_step_counts(0, runner.VIDEOS_PER_STEP, 1.1)


def test_real_only_stats_matches_pure_real_with_100_and_400_sim(tmp_path: Path) -> None:
    """Verify --real-only-stats anchors mean/std/class_weight to pure real even with 100/400 sim."""
    rng = np.random.default_rng(42)
    classes = 4
    feat_dim = 12
    store = FrameFeatureStore("rgb", tmp_path)

    real_centered = [rng.normal(loc=0.0, scale=1.0, size=(16, feat_dim)).astype(np.float32) for _ in range(6)]
    real_targets = [
        np.asarray([0, 0, 1, 1, 2, 2, 3, 0, 0, 1, 2, 3, 0, 0, 1, 0], dtype=np.int64)
        for _ in range(6)
    ]

    def _make_sim(count: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        # Deliberately shifted feature distribution and skewed foreground labels.
        sim_x = [rng.normal(loc=50.0, scale=5.0, size=(16, feat_dim)).astype(np.float32) for _ in range(count)]
        sim_y = [np.full(16, 1, dtype=np.int64) for _ in range(count)]
        return sim_x, sim_y

    sim100_x, sim100_y = _make_sim(100)
    sim400_x, sim400_y = _make_sim(400)

    base_mean, base_std, base_cw = runner.compute_training_stats(
        real_centered,
        real_targets,
        [False] * len(real_centered),
        feature_store=store,
        classes=classes,
        sim_weight=0.25,
        background_index=0,
        real_only_stats=True,
    )

    for sim_x, sim_y in ((sim100_x, sim100_y), (sim400_x, sim400_y)):
        mean_ro, std_ro, cw_ro = runner.compute_training_stats(
            real_centered + sim_x,
            real_targets + sim_y,
            [False] * len(real_centered) + [True] * len(sim_x),
            feature_store=store,
            classes=classes,
            sim_weight=0.25,
            background_index=0,
            real_only_stats=True,
        )
        assert np.array_equal(mean_ro, base_mean)
        assert np.array_equal(std_ro, base_std)
        assert np.array_equal(cw_ro, base_cw)

        # Without real_only_stats (default), shifted sim videos must affect stats.
        mean_all, std_all, cw_all = runner.compute_training_stats(
            real_centered + sim_x,
            real_targets + sim_y,
            [False] * len(real_centered) + [True] * len(sim_x),
            feature_store=store,
            classes=classes,
            sim_weight=0.25,
            background_index=0,
            real_only_stats=False,
        )
        assert not np.allclose(mean_all, base_mean)
        assert not np.allclose(std_all, base_std)
        assert not np.allclose(cw_all, base_cw)

    # End-to-end CPU smoke: fit_mstcn2_joint with real_only_stats=True + stratified_real_ratio=0.65
    # produces identical normalization stats for pure real vs real + 100 sim videos.
    def _build_videos(xs: list[np.ndarray], prefix: str, labels: list[int]) -> list[dict]:
        return [
            {
                "id": f"{prefix}_{i}",
                "source": f"{prefix}_{i}",
                "rgb": x,
                "times": np.asarray([1.0, 1.5, 2.0, 2.5], dtype=np.float64),
                "labels": np.asarray(labels, dtype=np.int64),
            }
            for i, x in enumerate(xs)
        ]

    real_videos = _build_videos(real_centered, "real", [0, 1, 2, 3])
    sim100_videos = _build_videos(sim100_x, "elec_b3d", [1, 1, 2, 1])
    cfg = {"hidden": 8, "layers": 2, "stages": 1, "dropout": 0.1}

    _, mean_pure, std_pure = runner.fit_mstcn2_joint(
        real_videos,
        classes,
        cfg,
        torch.device("cpu"),
        seed=7,
        feature_store=store,
        sim_ids=set(),
        sim_weight=0.25,
        train_steps=5,
        background_index=0,
        stratified_real_ratio=0.65,
        real_only_stats=True,
    )
    _, mean_joint, std_joint = runner.fit_mstcn2_joint(
        real_videos + sim100_videos,
        classes,
        cfg,
        torch.device("cpu"),
        seed=7,
        feature_store=store,
        sim_ids={v["id"] for v in sim100_videos},
        sim_weight=0.25,
        train_steps=5,
        background_index=0,
        stratified_real_ratio=0.65,
        real_only_stats=True,
    )
    assert np.array_equal(mean_joint, mean_pure)
    assert np.array_equal(std_joint, std_pure)


def test_train_or_resume_mstcn2_ensemble_rejects_mismatched_config(tmp_path: Path) -> None:
    dino_dir = tmp_path / "dino"
    dino_dir.mkdir()
    model_dir = tmp_path / "model"

    videos = []
    for idx, (vid, labels) in enumerate(
        (
            ("real_0", [0, 1, 2, 0]),
            ("elec_b3d000", [1, 2, 3, 1]),
            ("elec_b3d001", [2, 3, 1, 2]),
        )
    ):
        rgb = np.random.default_rng(10 + idx).normal(size=(20, 8)).astype(np.float32)
        np.savez_compressed(
            dino_dir / f"{vid}.npz",
            **{
                "global": np.random.default_rng(20 + idx).normal(size=(20, 8)).astype(np.float32),
                "hand": np.random.default_rng(30 + idx).normal(size=(20, 4)).astype(np.float32),
                "present": np.ones(20, dtype=bool),
            },
        )
        videos.append(
            {
                "id": vid,
                "source": vid,
                "rgb": rgb,
                "times": np.asarray([1.0, 1.5, 2.0, 2.5], dtype=np.float64),
                "labels": np.asarray(labels, dtype=np.int64),
            }
        )

    store = FrameFeatureStore("dino_hand_rgb", dino_dir)
    runner.register_videos_with_dino_dir(store, videos, dino_dir, require_dino_path=True)

    cfg = {"hidden": 8, "layers": 2, "stages": 1, "dropout": 0.1}
    actions = ["background", "wire_connect", "adjust_instrument", "read_instrument"]
    base_kwargs = {
        "actions": actions,
        "config": cfg,
        "feature_set": "dino_hand_rgb",
        "blend": 0.5,
        "feature_store": store,
        "sim_ids": {"elec_b3d000"},
        "sim_weight": 0.25,
        "seeds": 1,
        "train_steps": 2,
        "model_dir": model_dir,
        "device": torch.device("cpu"),
        "stratified_real_ratio": 0.65,
        "real_only_stats": True,
    }

    members1 = runner.train_or_resume_mstcn2_ensemble(videos[:2], **base_kwargs)
    saved_config_text = (model_dir / "config.json").read_text(encoding="utf-8")
    saved_config = json.loads(saved_config_text)
    assert saved_config["sim_videos"] == 1
    assert saved_config["sim_video_ids"] == ["elec_b3d000"]

    # Same config resumes normally and returns identical weights.
    members2 = runner.train_or_resume_mstcn2_ensemble(videos[:2], **base_kwargs)
    for (k1, v1), (k2, v2) in zip(
        members1[0][0].state_dict().items(), members2[0][0].state_dict().items(), strict=True
    ):
        assert k1 == k2
        assert torch.equal(v1, v2)

    # Mismatched sim_videos (count), sim_video_ids (same count, different ID),
    # stratified_real_ratio, real_only_stats, sim_weight, and feature_set must all be rejected.
    mismatch_cases = [
        ("sim_videos", videos, {"sim_ids": {"elec_b3d000", "elec_b3d001"}}),
        ("sim_video_ids", [videos[0], videos[2]], {"sim_ids": {"elec_b3d001"}}),
        ("stratified_real_ratio", videos[:2], {"stratified_real_ratio": 0.0}),
        ("real_only_stats", videos[:2], {"real_only_stats": False}),
        ("sim_weight", videos[:2], {"sim_weight": 0.5}),
        ("feature_set", videos[:2], {"feature_set": "rgb"}),
    ]
    for expected_field, run_videos, overrides in mismatch_cases:
        with pytest.raises(ValueError, match=f"{expected_field}.*--output"):
            runner.train_or_resume_mstcn2_ensemble(run_videos, **{**base_kwargs, **overrides})

    # Rejected resumes must never overwrite the existing config.json.
    assert (model_dir / "config.json").read_text(encoding="utf-8") == saved_config_text
