"""Turn a browser-exported universal action package into a trainable dataset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp

from universal_action_slots import (
    MODEL_ACTION_SLOT_COUNT,
    action_index_to_slot,
    action_slot_ranges,
    slot_mapping,
)


TARGET_FPS = 10.0
OBJECT_FPS = 5.0
MAX_ACTION_SLOTS = MODEL_ACTION_SLOT_COUNT
MIN_TRAINING_VIDEOS = 3


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ml/output/universal-action-datasets/latest"),
    )
    parser.add_argument("--root", type=Path, default=root)
    return parser.parse_args()


def resolve_path(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def generic_slot(action_label: str, action_labels: list[str]) -> int:
    try:
        index = action_labels.index(action_label)
    except ValueError as error:
        raise ValueError(
            f"标注动作 {action_label!r} 不在实验动作列表中：{action_labels}"
        ) from error
    return action_index_to_slot(index, len(action_labels), MAX_ACTION_SLOTS)


def validate_action_labels(value: object) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("实验 actionLabels 必须是非空数组")
    labels = [str(item).strip() for item in value]
    if not labels or any(not label for label in labels):
        raise ValueError("实验 actionLabels 不能包含空动作")
    if len(labels) != len(set(labels)):
        raise ValueError("实验 actionLabels 不能重复")
    return labels


def validate_video_segments(video: dict, action_labels: list[str]) -> None:
    segments = video.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError(f"视频 {video.get('fileName', video.get('id', 'unknown'))} 没有动作时间段标注")
    previous_end = 0.0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"视频动作段 {index + 1} 不是有效对象")
        action = str(segment.get("actionLabel", "")).strip()
        if action not in action_labels:
            raise ValueError(
                f"视频动作段 {index + 1} 的动作 {action!r} 不在实验动作列表中"
            )
        try:
            start = float(segment["startSeconds"])
            end = float(segment["endSeconds"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"视频动作段 {index + 1} 缺少有效起止时间") from error
        if not (start >= 0 and end > start):
            raise ValueError(f"视频动作段 {index + 1} 的时间范围无效：{start}–{end}")
        if start < previous_end:
            raise ValueError(f"视频动作段 {index + 1} 与前一个动作段重叠")
        previous_end = end


def validate_training_video_set(videos: list[dict], action_labels: list[str]) -> None:
    labeled_videos = [video for video in videos if video.get("segments")]
    if len(labeled_videos) < MIN_TRAINING_VIDEOS:
        raise ValueError(
            f"继续训练至少需要 {MIN_TRAINING_VIDEOS} 个不同的已标注视频；"
            "单个视频只能作为样例，不能代表有效训练"
        )
    covered = {
        str(segment.get("actionLabel", "")).strip()
        for video in labeled_videos
        for segment in video.get("segments", [])
    }
    missing = [label for label in action_labels if label not in covered]
    if missing:
        raise ValueError(f"训练视频没有覆盖全部动作，缺少：{missing}")


def open_package(package: Path, staging: Path) -> dict:
    if not package.is_file():
        raise FileNotFoundError(package)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package) as archive:
        total_uncompressed = 0
        for member in archive.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or '..' in member_path.parts:
                raise ValueError(f'训练包包含不安全路径：{member.filename}')
            total_uncompressed += member.file_size
            if total_uncompressed > 2 * 1024 * 1024 * 1024:
                raise ValueError('训练包解压后超过 2GB，已拒绝处理')
        archive.extractall(staging)
    manifest_path = staging / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("训练包缺少 manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schemaVersion") != 1 or manifest.get("packageType") != "universal-action-training":
        raise ValueError("不是受支持的通用动作继续训练包")
    return manifest


def write_pose_rows(writer: csv.writer, frame_index: int, timestamp_ms: int, landmarks: object) -> None:
    points = list(landmarks) if landmarks else []
    for landmark_id in range(33):
        point = points[landmark_id] if landmark_id < len(points) else None
        x = float(getattr(point, "x", 0.0) or 0.0)
        y = float(getattr(point, "y", 0.0) or 0.0)
        z = float(getattr(point, "z", 0.0) or 0.0)
        visibility = float(getattr(point, "visibility", 0.0) or 0.0)
        presence = float(getattr(point, "presence", 0.0) or 0.0)
        writer.writerow(
            [
                frame_index,
                timestamp_ms,
                landmark_id,
                f"landmark_{landmark_id}",
                x,
                y,
                z,
                x,
                y,
                visibility,
                presence,
                bool(0 <= x <= 1 and 0 <= y <= 1),
            ]
        )


def write_hand_rows(
    writer: csv.writer,
    frame_index: int,
    timestamp_ms: int,
    hand_landmarks: list[object],
    handedness: list[object],
) -> None:
    for hand_index, landmarks in enumerate(hand_landmarks):
        categories = handedness[hand_index] if hand_index < len(handedness) else []
        category = categories[0] if categories else None
        side = str(getattr(category, "category_name", "right") or "right").lower()
        side = "left" if "left" in side else "right"
        score = float(getattr(category, "score", 0.0) or 0.0)
        for landmark_id, point in enumerate(list(landmarks)[:21]):
            writer.writerow(
                [
                    frame_index,
                    timestamp_ms,
                    side,
                    hand_index,
                    landmark_id,
                    f"landmark_{landmark_id}",
                    True,
                    side,
                    score,
                    "mediapipe",
                    float(getattr(point, "x", 0.0) or 0.0),
                    float(getattr(point, "y", 0.0) or 0.0),
                    float(getattr(point, "z", 0.0) or 0.0),
                    0,
                    0,
                    0,
                    0,
                    0,
                    True,
                ]
            )


def extract_video(
    video_path: Path,
    dataset_dir: Path,
    pose_model: Path,
    hand_model: Path,
) -> int:
    media_dir = dataset_dir / "mediapipe_action_lite_hands"
    frames_dir = dataset_dir / "frames_5fps"
    media_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if source_fps <= 0:
        source_fps = TARGET_FPS

    pose_path = media_dir / "mediapipe_pose_full33.csv"
    hand_path = media_dir / "skeleton_hands42.csv"
    pose_header = [
        "frame_index", "timestamp_ms", "landmark_id", "landmark_name",
        "x_norm", "y_norm", "z_norm", "x_px", "y_px", "visibility",
        "presence", "in_frame",
    ]
    hand_header = [
        "frame_index", "timestamp_ms", "hand_side", "source_hand_index",
        "landmark_id", "landmark_name", "detected", "model_handedness",
        "handedness_score", "association_method", "x_norm", "y_norm",
        "z_norm", "x_px", "y_px", "x_world", "y_world", "z_world", "in_frame",
    ]
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
    )
    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_model)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    frame_index = 0
    sampled_index = 0
    next_sample_frame = 0.0
    with pose_path.open("w", encoding="utf-8", newline="") as pose_stream, hand_path.open(
        "w", encoding="utf-8", newline=""
    ) as hand_stream, PoseLandmarker.create_from_options(
        pose_options
    ) as pose_landmarker, HandLandmarker.create_from_options(
        hand_options
    ) as hand_landmarker:
        pose_writer = csv.writer(pose_stream)
        hand_writer = csv.writer(hand_stream)
        pose_writer.writerow(pose_header)
        hand_writer.writerow(hand_header)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index + 0.01 < next_sample_frame:
                frame_index += 1
                continue
            timestamp_ms = round(frame_index * 1000 / source_fps)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose_landmarker.detect_for_video(image, timestamp_ms)
            hand_result = hand_landmarker.detect_for_video(image, timestamp_ms)
            pose_landmarks = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else []
            write_pose_rows(pose_writer, sampled_index, timestamp_ms, pose_landmarks)
            write_hand_rows(
                hand_writer,
                sampled_index,
                timestamp_ms,
                list(hand_result.hand_landmarks),
                list(hand_result.handedness),
            )
            if sampled_index % 2 == 0:
                cv2.imwrite(
                    str(frames_dir / f"frame_{sampled_index // 2:06d}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
            sampled_index += 1
            next_sample_frame += source_fps / TARGET_FPS
            frame_index += 1
    capture.release()
    return sampled_index


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    package = resolve_path(root, args.package)
    output_dir = resolve_path(root, args.output_dir)
    staging = output_dir / "_package"
    manifest = open_package(package, staging)
    pose_model = root / "projects" / "public" / "models" / "mediapipe" / "pose_landmarker.task"
    hand_model = root / "projects" / "public" / "models" / "mediapipe" / "hand_landmarker.task"
    if not pose_model.is_file() or not hand_model.is_file():
        raise FileNotFoundError("缺少本地 MediaPipe 姿态或手部模型")

    datasets_root = output_dir / "datasets"
    if datasets_root.exists():
        shutil.rmtree(datasets_root)
    datasets_root.mkdir(parents=True, exist_ok=True)
    experiment = manifest["experiment"]
    if not isinstance(experiment, dict):
        raise ValueError("训练包缺少有效 experiment 配置")
    action_labels = validate_action_labels(experiment.get("actionLabels"))
    package_videos = manifest.get("videos")
    if not isinstance(package_videos, list) or not package_videos:
        raise ValueError("训练包没有视频")
    validate_training_video_set(
        [video for video in package_videos if isinstance(video, dict)],
        action_labels,
    )
    mapping = slot_mapping(action_labels)
    prepared_datasets: list[dict[str, object]] = []
    for video in package_videos:
        if not isinstance(video, dict):
            raise ValueError("训练包包含无效视频条目")
        validate_video_segments(video, action_labels)
        source = staging / video["archivePath"]
        if not source.is_file():
            raise FileNotFoundError(source)
        dataset_dir = datasets_root / str(video["id"])
        dataset_dir.mkdir(parents=True, exist_ok=True)
        source_copy = dataset_dir / "source_videos" / Path(video["fileName"]).name
        source_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, source_copy)
        sampled_frames = extract_video(source, dataset_dir, pose_model, hand_model)
        segment_rows: list[dict[str, object]] = []
        for segment in video["segments"]:
            source_action = str(segment["actionLabel"]).strip()
            source_action_index = action_labels.index(source_action)
            slot = action_index_to_slot(
                source_action_index, len(action_labels), MAX_ACTION_SLOTS
            )
            slot_range = action_slot_ranges(len(action_labels), MAX_ACTION_SLOTS)[slot]
            segment_rows.append(
                {
                    "start_s": float(segment["startSeconds"]),
                    "end_s": float(segment["endSeconds"]),
                    "step_label": f"实验步骤{slot + 1}",
                    "source_video": video["id"],
                    "source_action": source_action,
                    "source_action_index": source_action_index,
                    "source_action_count": len(action_labels),
                    "slot_index": slot,
                    "slot_action_start": slot_range.action_start,
                    "slot_action_end": slot_range.action_end - 1,
                }
            )
        if not segment_rows:
            raise ValueError(f"视频 {video['fileName']} 没有动作时间段标注")
        with (dataset_dir / "action_segments.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(segment_rows[0]))
            writer.writeheader()
            writer.writerows(segment_rows)
        dataset_info = {
            "schemaVersion": 1,
            "datasetType": "universal-action-training",
            "experiment": experiment,
            "video": video,
            "sampledFrames": sampled_frames,
            "segments": len(segment_rows),
            "labelMode": "experiment-key-step-slots",
            "slotCount": MAX_ACTION_SLOTS,
            "slotMapping": mapping,
        }
        (dataset_dir / "dataset-info.json").write_text(
            json.dumps(dataset_info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        prepared_datasets.append(
            {
                "id": f"custom-{video['id']}",
                "directory": str(dataset_dir),
                "video": video["fileName"],
                "segments": len(segment_rows),
                "slotMapping": mapping,
            }
        )

    if not prepared_datasets:
        raise ValueError("训练包没有视频")
    prepared = {
        "schemaVersion": 1,
        "packageType": "universal-action-training",
        "experiment": experiment,
        "slotCount": MAX_ACTION_SLOTS,
        "slotMapping": mapping,
        "datasets": prepared_datasets,
    }
    (output_dir / "prepared.json").write_text(
        json.dumps(prepared, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"datasets": prepared_datasets, "prepared": str(output_dir / 'prepared.json')}, ensure_ascii=False))


if __name__ == "__main__":
    main()
