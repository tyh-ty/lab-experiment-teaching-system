import numpy as np

from extract_hand_boxes import union_box
from extract_hand_features import crop_square, fill_boxes
from train_hand_context_model import hand_inputs, select_arm


def test_union_box_covers_all_hands_and_marks_no_hands_as_nan():
    assert union_box([[(0.2, 0.3)], [(0.6, 0.1)]]).tolist() == np.asarray([0.2, 0.1, 0.6, 0.3], np.float32).tolist()
    assert np.isnan(union_box([])).all()


def test_fill_boxes_uses_nearest_detection_within_limit_only():
    boxes = np.full((20, 4), np.nan, np.float32)
    boxes[2] = 0.1
    boxes[6] = 0.5

    filled = fill_boxes(boxes, limit=3)

    assert filled[3, 0] == np.float32(0.1) and filled[5, 0] == np.float32(0.5)
    assert np.isnan(filled[10, 0])


def test_crop_square_stays_in_frame_for_a_box_on_the_edge():
    crop = crop_square(np.zeros((100, 200, 3), np.uint8), np.asarray([0.95, 0.9, 1.0, 1.0]))

    assert crop.shape == (3, 224, 224)


def test_hand_inputs_pool_past_frames_and_report_presence():
    features = np.zeros((20, 768), np.float32)
    features[5] = 6
    present = np.ones(20, bool)
    present[:3] = False

    x = hand_inputs(20, np.asarray([1.0]), features, present)[0]

    # 1 秒对应第 5 帧，上下文帧为 0,0,0,0,2,5，其中只有第 5 帧检测到手。
    video_mean = 6 / 17
    assert x.shape == (2305,)
    assert np.isclose(x[0], (6 - video_mean) / 6)
    assert np.isclose(x[768], 6 - video_mean)
    assert np.isclose(x[1536], 6 - video_mean)
    assert np.isclose(x[-1], 1 / 6)


def test_select_arm_rejects_large_accuracy_loss_even_with_better_recall():
    trials = [{"arm": "rgb", "accuracy": 0.5, "macro_recall": 0.3},
              {"arm": "hand", "accuracy": 0.3, "macro_recall": 0.6},
              {"arm": "fusion", "accuracy": 0.495, "macro_recall": 0.4}]

    assert select_arm(trials)["arm"] == "fusion"


def test_sharpen_keeps_the_winner_and_raises_confidence():
    from calibrate_hand_context_model import sharpen

    p = np.asarray([[0.4, 0.35, 0.25]])
    sharper = sharpen(p, 0.5)

    assert sharper.argmax() == 0 and sharper.max() > 0.4
    assert np.isclose(sharper.sum(), 1)


def test_match_temperature_reaches_the_reference_acceptance():
    from calibrate_hand_context_model import match_temperature

    blend = np.asarray([[0.45, 0.3, 0.25]] * 10)
    reference = np.asarray([[0.9, 0.05, 0.05]] * 10)

    assert match_temperature(blend, reference)["acceptance"] == 1.0
