import numpy as np

from extract_vjepa2_features import clip_ends, clip_indices
from train_vjepa2_context_model import per_frame


def test_clip_indices_end_at_the_frame_and_repeat_the_first_frame_at_start():
    assert clip_indices(20).tolist() == list(range(5, 21))
    assert clip_indices(2).tolist() == [0] * 14 + [1, 2]


def test_clip_ends_always_include_the_last_frame():
    assert clip_ends(7).tolist() == [0, 3, 6]
    assert clip_ends(8).tolist() == [0, 3, 6, 7]


def test_per_frame_uses_the_latest_clip_that_has_already_ended():
    ends = np.asarray([0, 3, 6, 7])
    features = np.asarray([[0.0], [3.0], [6.0], [7.0]])

    assert per_frame(ends, features, 8)[:, 0].tolist() == [0, 0, 0, 3, 3, 3, 6, 7]
