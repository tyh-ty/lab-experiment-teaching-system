"""Ungraded whole-video observations for the experiment rubric service.

Extraction uses the installed MediaPipe runtime; prediction can run in the
project's separate Torch runtime. Neither stage reads action annotations.
"""

import argparse
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def validated_candidate(candidate: Path) -> dict[str, Any]:
    """Validate the snapshot before importing any of its model/runtime code."""
    config = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
    checks = {
        candidate / config["rgb_backbone"]: config["rgb_backbone_sha256"],
        candidate / config["skeleton"]: config["skeleton_sha256"],
        candidate / config["head_onnx"]: config["onnx_sha256"],
    }
    checks.update(
        {
            candidate / "runtime" / name: value
            for name, value in config["runtime_files"].items()
        }
    )
    for path, expected in checks.items():
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        if hasher.hexdigest() != expected:
            raise ValueError("动作候选文件或固定运行代码的摘要不一致")
    if config["feature_size"] != 3328 or config["sequence_length"] != 6:
        raise ValueError("此入口仅支持当前 3 秒上下文与局部画面候选")
    sys.path.insert(0, str(candidate / "runtime"))
    return config


def sample_observed_frames(
    capture: Any, position_msec: int
) -> Iterator[tuple[Any, float]]:
    """Keep decoder timestamps, normalized to the first decoded video frame."""
    origin, previous, target = None, None, 0.0
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        observed = float(capture.get(position_msec)) / 1000
        if not np.isfinite(observed) or (previous is not None and observed <= previous):
            raise ValueError("视频解码时间戳不可用或不递增，请人工复核该视频")
        if origin is None:
            origin = observed
        previous = observed
        elapsed = observed - origin
        if elapsed + 1e-7 >= target:
            yield frame, elapsed
            target += 0.1


def context_indices(times: np.ndarray, endpoint: int) -> np.ndarray:
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or not (0 <= endpoint < len(times))
        or (np.diff(times) < 0.05).any()
        or (np.diff(times) > 0.15).any()
    ):
        raise ValueError("需要连续、递增的约 10 FPS 观测帧")
    observed = times[::2]
    targets = np.maximum(
        observed[0], np.linspace(times[endpoint] - 3, times[endpoint], 6)
    )
    return np.maximum(0, np.searchsorted(observed, targets, side="right") - 1)


def accept_label(probabilities: np.ndarray, config: dict[str, Any]) -> str:
    order = np.argsort(probabilities)[::-1]
    winner = config["labels"][int(order[0])]
    if (
        not winner["inference_enabled"]
        or probabilities[order[0]] < config["minimum_confidence"]
        or probabilities[order[0]] - probabilities[order[1]] < config["minimum_margin"]
    ):
        return "unknown"
    return winner["id"]


def merge_observations(
    rows: list[dict[str, Any]], duration: float
) -> list[dict[str, Any]]:
    segments = []
    current = None
    for index, row in enumerate(rows):
        end = min(
            duration,
            row["time"] + 0.5,
            rows[index + 1]["time"] if index + 1 < len(rows) else duration,
        )
        if row["label"] in {"unknown", "background"}:
            current = None
            continue
        if end <= row["time"]:
            continue
        context_start = row.get("contextStart", row["time"])
        context_end = row.get("contextEnd", end)
        if (
            current is not None
            and current["label"] == row["label"]
            and row["time"] - current["decisionEnd"] < 0.05
        ):
            current["end"] = context_end
            current["decisionEnd"] = end
            current["confidence"] = min(current["confidence"], row["confidence"])
        else:
            current = {
                "id": f"observation-{len(segments) + 1}",
                "label": row["label"],
                "start": context_start,
                "end": context_end,
                "confidence": row["confidence"],
                "decisionTime": row["time"],
                "decisionEnd": end,
                "source": "action-context-candidate",
                "score": None,
            }
            segments.append(current)
    return segments


def extract(video: Path, work_dir: Path) -> None:
    import cv2
    import mediapipe as mp
    from continue_real_action_model import DETECTOR_SHA256, object_frame, session
    from real_lab_training import digest, write_json
    from train_pendulum_action_model import (
        FEATURE_SCHEMA_V3,
        apply_feature_schema,
        is_face_false_positive_hand,
    )

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not np.isfinite(fps) or fps < 10 or frames < 32:
            raise ValueError(
                "此候选需要至少约 3.2 秒、10 FPS 以上的视频；其余视频保留人工步骤评价"
            )
        detector_path = (
            ROOT
            / "projects_backup_20260907/public/models/lab-yolo/detector-legacy.onnx"
        )
        if digest(detector_path) != DETECTOR_SHA256:
            raise ValueError("原骨架模型器材通道的权重摘要不一致")
        config = json.loads(
            detector_path.with_name("detector-legacy-config.json").read_text(
                encoding="utf-8"
            )
        )
        detector = session(detector_path)
        pose_options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(ROOT / "backend/models/pose_landmarker.task")
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
        )
        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(ROOT / "backend/models/hand_landmarker.task")
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        frame_dir = work_dir / "frames_5fps"
        frame_dir.mkdir(exist_ok=True)
        rows, timestamps = [], []
        objects = np.zeros(25, np.float32)
        with (
            mp.tasks.vision.PoseLandmarker.create_from_options(
                pose_options
            ) as pose_model,
            mp.tasks.vision.HandLandmarker.create_from_options(
                hand_options
            ) as hand_model,
        ):
            for index, (frame, timestamp) in enumerate(
                sample_observed_frames(cap, cv2.CAP_PROP_POS_MSEC)
            ):
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                pose_result = pose_model.detect_for_video(
                    image, round(timestamp * 1000)
                )
                hand_result = hand_model.detect_for_video(
                    image, round(timestamp * 1000)
                )
                values = np.zeros(285, np.float32)
                if pose_result.pose_landmarks:
                    for landmark_id, point in enumerate(pose_result.pose_landmarks[0]):
                        values[landmark_id * 4 : landmark_id * 4 + 4] = (
                            np.clip(point.x, 0, 1),
                            np.clip(point.y, 0, 1),
                            np.clip(point.z, -1, 1),
                            np.clip(point.visibility or 0, 0, 1),
                        )
                hands = []
                for points in hand_result.hand_landmarks:
                    hand = np.array(
                        [
                            [
                                np.clip(point.x, 0, 1),
                                np.clip(point.y, 0, 1),
                                np.clip(point.z, -1, 1),
                            ]
                            for point in points
                        ],
                        np.float32,
                    ).reshape(-1)
                    if not is_face_false_positive_hand(hand, values[:132]):
                        hands.append(hand)
                hands.sort(key=lambda hand: float(hand[0]))
                for slot, hand in enumerate(hands[:2]):
                    values[132 + slot * 63 : 195 + slot * 63] = hand
                    values[258 + slot] = 1
                if index % 2 == 0:
                    frame_path = frame_dir / f"frame_{index // 2:06d}.jpg"
                    if not cv2.imwrite(
                        str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]
                    ):
                        raise OSError("无法保存视频采样画面")
                    objects = object_frame(
                        cv2.imread(str(frame_path)), detector, config
                    )
                values[260:] = objects
                rows.append(values)
                timestamps.append(timestamp)
        raw, times = np.stack(rows), np.array(timestamps)
    finally:
        cap.release()
    if len(times) < 32:
        raise ValueError("视频解码得到的有效时序不足")
    context_indices(times, len(times) - 1)
    np.savez_compressed(
        work_dir / "features.npz",
        features=apply_feature_schema(raw, FEATURE_SCHEMA_V3),
        times=times,
    )
    write_json(
        work_dir / "source.json",
        {
            "sha256": digest(video),
            "duration": float(times[-1] + 0.1),
            "sampling": "observed decoder PTS, origin normalized;10fps nominal, RGB alternate observations",
            "sampleCount": len(times),
        },
    )


def predict(work_dir: Path, candidate: Path) -> None:
    config = validated_candidate(candidate)
    import cv2
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file
    from real_lab_training import write_json

    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views
    from region_views import region_views
    from train_pendulum_action_model import TemporalActionNet

    with np.load(work_dir / "features.npz", allow_pickle=False) as saved:
        raw, times = saved["features"], saved["times"]
    if raw.shape != (len(times), 285) or not np.isfinite(raw).all():
        raise ValueError("动作特征形状或数值无效")
    context_indices(times, len(times) - 1)
    # Do not classify the initial context before a complete observed 3s history.
    endpoints = np.arange(31, len(times), 5)
    maps = [context_indices(times, int(index)) for index in endpoints]
    needed = sorted({int(index) for indices in maps for index in indices})
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(candidate / config["rgb_backbone"], device)
    encoded = {}
    for offset in range(0, len(needed), 12):
        batch_indices = needed[offset : offset + 12]
        global_views, locals_ = [], []
        for index in batch_indices:
            frame = cv2.imread(str(work_dir / "frames_5fps" / f"frame_{index:06d}.jpg"))
            if frame is None:
                raise ValueError("缺少视频采样画面")
            global_views.append(image_views(frame))
            locals_.append(region_views(frame))
        with (
            torch.inference_mode(),
            torch.autocast(device.type, enabled=device.type == "cuda"),
        ):
            pixels = np.concatenate(
                [np.concatenate(global_views), np.concatenate(locals_)]
            )
            values = backbone(torch.from_numpy(pixels).to(device)).float().cpu().numpy()
        size = len(batch_indices)
        rgb, local = (
            values[: size * 2].reshape(size, 1536),
            values[size * 2 :].reshape(size, 1536),
        )
        for index, global_value, local_value in zip(
            batch_indices, rgb, local, strict=True
        ):
            encoded[index] = (global_value, local_value)
        print(f"RGB observations {offset + size}/{len(needed)}", flush=True)
    state = load_file(str(candidate / config["skeleton"]))
    body = TemporalActionNet(
        state["feature_mean"].numpy(),
        state["feature_std"].numpy(),
        len(config["labels"]),
        use_motion_branch=True,
    )
    body.load_state_dict(state, strict=True)
    body.eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session_ = ort.InferenceSession(
        str(candidate / config["head_onnx"]),
        options,
        providers=["CPUExecutionProvider"],
    )
    predictions = []
    for endpoint, indices in zip(endpoints, maps, strict=True):
        with torch.inference_mode():
            skeleton = body.encode_features(
                torch.from_numpy(raw[endpoint - 11 : endpoint + 1].T[None])
            ).numpy()
        rgb = np.stack([encoded[int(index)][0] for index in indices])
        local = np.stack([encoded[int(index)][1] for index in indices])
        features = np.concatenate([rgb, np.repeat(skeleton, 6, axis=0), local], axis=1)[
            None
        ].astype(np.float32)
        logits = session_.run(None, {"features": features})[0][0]
        if not np.isfinite(logits).all():
            raise ValueError("模型输出非有限值")
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        predictions.append(
            {
                "time": float(times[endpoint]),
                "contextStart": float(times[::2][indices[0]]),
                "contextEnd": float(times[endpoint]),
                "label": accept_label(probabilities, config),
                "confidence": float(probabilities.max()),
            }
        )
    source = json.loads((work_dir / "source.json").read_text(encoding="utf-8"))
    result = {
        "observations": merge_observations(predictions, source["duration"]),
        "modelInfo": {
            "name": "RGB＋骨架＋3秒上下文动作候选",
            "modelSha256": config["onnx_sha256"],
            "note": "仅提供相关动作候选；84.27%为既有开发片段成绩，不代表本视频评分准确率",
        },
        "source": source,
        "predictions": predictions,
    }
    write_json(work_dir / "observations.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["extract", "predict"], required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    if arguments.stage == "extract":
        if arguments.video is None:
            parser.error("extract requires --video")
        validated_candidate(arguments.candidate)
        extract(arguments.video, arguments.work_dir)
    else:
        predict(arguments.work_dir, arguments.candidate)
