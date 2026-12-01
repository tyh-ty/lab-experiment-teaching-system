import numpy as np

from extract_dinov2_features import to_imagenet
from train_dinov2_context_model import blend_names


def test_to_imagenet_converts_from_minus_one_to_one_scale():
    views = np.full((1, 3, 2, 2), 1.0, np.float32)

    converted = to_imagenet(views)

    assert np.isclose(converted[0, 0, 0, 0], (1 - 0.485) / 0.229)
    assert np.isclose(converted[0, 2, 1, 1], (1 - 0.406) / 0.225)


def test_blend_names_cover_single_heads_and_unique_combinations():
    names = blend_names()

    assert names[:4] == ["rgb", "dino", "dinohand", "vithand"]
    assert "rgb+dino" in names and "rgb+dino+dinohand" in names
    assert len(names) == len(set(names)) == 14
