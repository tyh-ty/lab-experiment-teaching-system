"""Unit tests for emotion refinement, YuNet face detection, EmotionViT fallbacks, and safety degradation."""

from types import SimpleNamespace
import unittest

import numpy as np
import pytest

import emotion_safety as es
from emotion_safety import (
    EmotionViT,
    YuNetFaceDetector,
    aggregate_safety_analysis,
    predict_behavior,
    refine_emotion_prediction,
)


class EmotionRefinementTests(unittest.TestCase):
    def test_bilateral_smile_overrides_false_negative_prediction(self):
        probabilities = {
            "anger": 0.05,
            "disgust": 0.03,
            "fear": 0.02,
            "happiness": 0.03,
            "neutral": 0.15,
            "sadness": 0.70,
            "surprise": 0.02,
        }
        blendshapes = {
            "mouthSmileLeft": 0.405,
            "mouthSmileRight": 0.301,
            "cheekSquintLeft": 0.0,
            "cheekSquintRight": 0.0,
            "mouthFrownLeft": 0.0003,
            "mouthFrownRight": 0.0004,
            "browInnerUp": 0.146,
            "mouthShrugLower": 0.004,
        }

        kind, label, confidence, refined, signals = refine_emotion_prediction(
            probabilities, blendshapes=blendshapes
        )

        self.assertEqual(kind, "happiness")
        self.assertEqual(label, "开心")
        self.assertGreater(confidence, 0.55)
        self.assertGreater(refined["happiness"], refined["sadness"])
        self.assertTrue(signals["stableSmile"])

    def test_ambiguous_prediction_is_rejected(self):
        kind, label, confidence, _, _ = refine_emotion_prediction({
            "anger": 0.10,
            "disgust": 0.05,
            "fear": 0.05,
            "happiness": 0.26,
            "neutral": 0.30,
            "sadness": 0.14,
            "surprise": 0.10,
        })

        self.assertEqual(kind, "uncertain")
        self.assertEqual(label, "表情不确定")
        self.assertAlmostEqual(confidence, 0.30)

    def test_one_sided_mouth_motion_does_not_force_happiness(self):
        kind, _, _, _, signals = refine_emotion_prediction(
            {
                "anger": 0.05,
                "disgust": 0.05,
                "fear": 0.05,
                "happiness": 0.08,
                "neutral": 0.60,
                "sadness": 0.12,
                "surprise": 0.05,
            },
            blendshapes={
                "mouthSmileLeft": 0.55,
                "mouthSmileRight": 0.04,
            },
        )

        self.assertEqual(kind, "neutral")
        self.assertFalse(signals["stableSmile"])


def _make_yunet_outputs(entries_by_stride):
    """Build synthetic YuNet ONNX outputs for strides 8, 16, 32."""
    names = []
    arrays = []
    for stride in YuNetFaceDetector.STRIDES:
        grid = YuNetFaceDetector.INPUT_SIZE // stride
        n = grid * grid
        cls_arr = np.zeros((1, n, 1), dtype=np.float32)
        obj_arr = np.zeros((1, n, 1), dtype=np.float32)
        bbox_arr = np.zeros((1, n, 4), dtype=np.float32)
        for idx, score_cls, score_obj, ltrb in entries_by_stride.get(stride, []):
            cls_arr[0, idx, 0] = score_cls
            obj_arr[0, idx, 0] = score_obj
            bbox_arr[0, idx] = ltrb
        names.extend([f"cls_{stride}", f"obj_{stride}", f"bbox_{stride}"])
        arrays.extend([cls_arr, obj_arr, bbox_arr])
    return names, arrays


class _FakeOnnxSession:
    def __init__(self, output_names, outputs, input_name="input"):
        self._input_name = input_name
        self._output_names = output_names
        self._outputs = outputs

    def get_inputs(self):
        return [SimpleNamespace(name=self._input_name)]

    def get_outputs(self):
        return [SimpleNamespace(name=n) for n in self._output_names]

    def run(self, _output_names, _feed_dict):
        return self._outputs


def test_yunet_detect_empty_returns_none():
    detector = object.__new__(YuNetFaceDetector)
    names, arrays = _make_yunet_outputs({})
    detector.sess = _FakeOnnxSession(names, arrays)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert detector.detect(frame) is None


def test_yunet_detect_nms_and_coordinate_mapping():
    detector = object.__new__(YuNetFaceDetector)
    # Stride 32 -> grid = 20. Cell (row=10, col=10) -> idx=210, center=(336, 336).
    # Put two heavily overlapping detections at idx=210 (score 0.9) and idx=211 (score 0.72).
    # NMS should keep idx=210 and map back from 640x640 to 1280x720.
    names, arrays = _make_yunet_outputs({
        32: [
            (210, 0.95, 0.95, [2.0, 2.0, 2.0, 2.0]),  # [272, 272, 400, 400] (128x128)
            (211, 0.85, 0.85, [2.5, 2.0, 1.5, 2.0]),  # heavily overlaps idx=210
        ]
    })
    detector.sess = _FakeOnnxSession(names, arrays)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    box = detector.detect(frame, score_thresh=0.6, nms_thresh=0.3)
    assert box is not None
    x, y, bw, bh = box
    # sx = 1280/640 = 2.0, sy = 720/640 = 1.125
    assert pytest.approx(x, abs=1.0) == 272 * 2.0
    assert pytest.approx(y, abs=1.0) == 272 * 1.125
    assert pytest.approx(bw, abs=1.0) == 128 * 2.0
    assert pytest.approx(bh, abs=1.0) == 128 * 1.125


def test_emotion_vit_detect_face_fallbacks_and_predict(monkeypatch):
    vit = object.__new__(EmotionViT)
    vit.resize_interpolation = "auto"
    logits = np.array([[0.1, 0.0, 0.0, 3.0, 0.5, 0.0, 0.0]], dtype=np.float32)
    vit.sess = _FakeOnnxSession(["logits"], [logits])

    frame = np.full((300, 400, 3), 128, dtype=np.uint8)

    # 1. YuNet returns a valid face box -> 1.45x square crop
    vit.face_detector = SimpleNamespace(detect=lambda _f: [100.0, 80.0, 80.0, 80.0])
    crop = vit.detect_face(frame)
    assert crop is not None
    assert crop.shape[0] >= 100 and crop.shape[1] >= 100

    # 2. YuNet returns None -> falls back to get_face_crop(frame, pose_landmarks)
    vit.face_detector = SimpleNamespace(detect=lambda _f: None)
    sentinel_crop = np.full((64, 64, 3), 200, dtype=np.uint8)
    monkeypatch.setattr(es, "get_face_crop", lambda f, lms: sentinel_crop)
    assert vit.detect_face(frame, pose_landmarks=["dummy"]) is sentinel_crop

    # 3. Neither YuNet nor pose_landmarks available -> returns None
    vit.face_detector = None
    assert vit.detect_face(frame, pose_landmarks=None) is None

    # 4. Predict returns expected 7-class mapping
    kind, label, conf, probs = vit.predict(sentinel_crop)
    assert kind == "happiness"
    assert label == "开心"
    assert conf > 0.7
    assert set(probs.keys()) == set(EmotionViT.CLASSES)


def test_behavior_inference_failure_marks_safety_degraded_not_safe(monkeypatch, caplog):
    monkeypatch.setattr(
        es,
        "_get_behavior_mlp",
        lambda: SimpleNamespace(predict=lambda _feats: (_ for _ in ()).throw(RuntimeError("model corrupt"))),
    )
    monkeypatch.setattr(es, "extract_behavior_features", lambda *a, **kw: np.zeros(10, dtype=np.float32))

    with pytest.raises(RuntimeError, match="model corrupt"):
        predict_behavior([], model_mode="mlp")
    assert "Behavior inference failed" in caplog.text

    degraded = aggregate_safety_analysis(
        glove_frames=[],
        cup_frames=[],
        posture_risk_frames=[],
        behavior_windows=[],
        n_samples=10,
        behavior_errors=["model corrupt"],
        behavior_windows_succeeded=0,
    )
    assert degraded["status"] == "degraded"
    assert degraded["behaviorStatus"] == "unavailable"
    assert degraded["degraded"] is True
    assert degraded["behaviorError"] == "model corrupt"

    healthy = aggregate_safety_analysis(
        glove_frames=[],
        cup_frames=[],
        posture_risk_frames=[],
        behavior_windows=[],
        n_samples=10,
        behavior_errors=[],
        behavior_windows_succeeded=2,
    )
    assert healthy["status"] == "safe"
    assert healthy["behaviorStatus"] == "ok"
    assert healthy["degraded"] is False
    assert healthy["behaviorError"] is None


if __name__ == "__main__":
    unittest.main()
