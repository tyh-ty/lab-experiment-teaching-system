import numpy as np
import pytest
import torch

from mstcn2_model import FrameFeatureStore, MSTCN2, RefinementStage
from train_temporal_segmentation import (
    TemporalSegmenter,
    fit_segmenter,
    fold_sources,
    frame_labels,
    segment_probabilities,
    segmentation_loss,
    select_trial,
    window_frames,
)

CONFIG = {"hidden": 8, "layers": 3, "stages": 2, "dropout": 0.1}


def video(source="a", frames=40, times=(1.2, 1.7, 2.2, 6.0), labels=(1, 1, 1, 2)):
    return {"id": source, "source": source, "rgb": np.random.default_rng(0).normal(size=(frames, 1536)).astype(np.float32),
            "times": np.asarray(times), "labels": np.asarray(labels, np.int64)}


def test_window_frames_clip_to_last_frame():
    assert window_frames(np.asarray([0.0, 1.0, 100.0]), 10).tolist() == [0, 5, 9]


def test_frame_labels_fill_short_gaps_but_not_long_ones_or_label_changes():
    target = frame_labels(video())

    assert target[6:12].tolist() == [1] * 6
    assert target[11] == 1
    assert target[12:30].tolist() == [-1] * 18
    assert target[30] == 2


def test_segmenter_keeps_time_length_for_every_stage():
    outputs = TemporalSegmenter(1536, 5, CONFIG)(torch.zeros(1, 1536, 17))

    assert [item.shape for item in outputs] == [torch.Size([1, 5, 17])] * 2


def test_fold_sources_partition_every_source_once():
    folds = fold_sources([video(source) for source in "abcdefg"], 3, 1)

    assert sorted(item for fold in folds for item in fold) == list("abcdefg")
    assert all(fold for fold in folds)


def test_fit_and_predict_give_a_distribution_for_each_frame():
    member = fit_segmenter([video()], 5, CONFIG, torch.device("cpu"), 1, train_steps=2)

    probabilities = segment_probabilities([member], video()["rgb"], torch.device("cpu"))

    assert probabilities.shape == (40, 5)
    assert np.allclose(probabilities.sum(1), 1)


def test_mstcn2_shapes_weight_sharing_and_gradients():
    cfg2 = {"hidden": 8, "layers": 3, "stages": 2, "dropout": 0.1}
    cfg3 = {"hidden": 8, "layers": 3, "stages": 3, "dropout": 0.1}
    model2 = MSTCN2(32, 5, cfg2)
    model3 = MSTCN2(32, 5, cfg3)

    assert isinstance(model3.refine, RefinementStage)
    params2 = sum(p.numel() for p in model2.parameters())
    params3 = sum(p.numel() for p in model3.parameters())
    assert params2 == params3

    x = torch.randn(1, 32, 17, requires_grad=True)
    outputs = model3(x)
    assert [item.shape for item in outputs] == [torch.Size([1, 5, 17])] * 3

    target = torch.randint(0, 5, (1, 17))
    loss = segmentation_loss(outputs, target, torch.ones(5))
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model3.first.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model3.refine.parameters())


def test_frame_feature_store_hand_mask_and_3841_alignment(tmp_path):
    rng = np.random.default_rng(42)
    frames = 20
    vid = video("sample", frames=frames)
    global_feat = rng.normal(loc=2.0, size=(frames, 1536)).astype(np.float32)
    hand_feat = rng.normal(loc=5.0, size=(frames, 768)).astype(np.float32)
    present = np.zeros(frames, dtype=bool)
    present[4:12] = True
    np.savez_compressed(tmp_path / "sample.npz", **{"global": global_feat, "hand": hand_feat, "present": present})

    store = FrameFeatureStore("dino_hand_rgb", tmp_path).register([vid])
    aligned = store.get(vid["rgb"])
    assert aligned.shape == (frames, 3841)
    assert np.allclose(aligned[~present, 1536:2304], 0.0)
    assert np.allclose(aligned[present, 1536:2304].mean(0), 0.0, atol=1e-5)
    assert np.allclose(aligned[:, -1], present.astype(np.float32))

    mean, std = store.compute_normalization([aligned])
    assert mean[-1] == 0.0 and std[-1] == 1.0

    bad_vid = video("bad", frames=frames + 1)
    np.savez_compressed(tmp_path / "bad.npz", **{"global": global_feat, "hand": hand_feat, "present": present})
    with pytest.raises(ValueError, match="Frame count mismatch"):
        FrameFeatureStore("dino_hand_rgb", tmp_path).register([bad_vid])


def test_select_trial_respects_accuracy_constraint_and_fallback():
    trials = [
        {"config": {"stages": 1}, "blend": 0.0, "accuracy": 0.50, "macro_recall": 0.30},
        {"config": {"stages": 3}, "blend": 0.25, "accuracy": 0.495, "macro_recall": 0.36},
        {"config": {"stages": 3}, "blend": 1.0, "accuracy": 0.42, "macro_recall": 0.45},
    ]
    selected, satisfied, eligible = select_trial(trials, baseline_accuracy=0.50, max_accuracy_drop=0.01)
    assert satisfied is True
    assert eligible == 2
    assert selected["blend"] == 0.25

    fallback_trials = [
        {"config": {"stages": 1}, "blend": 0.5, "accuracy": 0.45, "macro_recall": 0.35},
        {"config": {"stages": 3}, "blend": 1.0, "accuracy": 0.40, "macro_recall": 0.38},
    ]
    selected_fb, satisfied_fb, eligible_fb = select_trial(fallback_trials, baseline_accuracy=0.50, max_accuracy_drop=0.01)
    assert satisfied_fb is False
    assert eligible_fb == 0
    assert selected_fb["blend"] == 0.5
