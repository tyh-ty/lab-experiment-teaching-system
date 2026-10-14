import argparse
import csv
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

UPPER_JOINTS = [
    (0, "head", 0),
    (1, "neck", (11, 12)),
    (2, "left_shoulder", 11),
    (3, "left_elbow", 13),
    (4, "left_wrist", 15),
    (5, "right_shoulder", 12),
    (6, "right_elbow", 14),
    (7, "right_wrist", 16),
    (8, "left_hip", 23),
    (9, "right_hip", 24),
]

UPPER_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
    (2, 8),
    (5, 9),
    (8, 9),
]

HAND_LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_finger_mcp",
    "index_finger_pip",
    "index_finger_dip",
    "index_finger_tip",
    "middle_finger_mcp",
    "middle_finger_pip",
    "middle_finger_dip",
    "middle_finger_tip",
    "ring_finger_mcp",
    "ring_finger_pip",
    "ring_finger_dip",
    "ring_finger_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

HAND_CONNECTIONS = [
    (0, 1),
    (1, 5),
    (5, 9),
    (9, 13),
    (13, 17),
    (17, 0),
    (1, 2),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (7, 8),
    (9, 10),
    (10, 11),
    (11, 12),
    (13, 14),
    (14, 15),
    (15, 16),
    (17, 18),
    (18, 19),
    (19, 20),
]


class MediaPipeExitStack(ExitStack):
    """Optionally leave MediaPipe objects open for a final os._exit()."""

    def __init__(self, skip_close=False):
        super().__init__()
        self.skip_close = skip_close

    def __exit__(self, exc_type, exc_value, traceback):
        if self.skip_close and exc_type is None:
            return False
        return super().__exit__(exc_type, exc_value, traceback)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract MediaPipe pose landmarks, an upper-body skeleton, and "
            "optional left/right hand landmarks."
        )
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument(
        "--hand-model",
        type=Path,
        help="Optional MediaPipe Hand Landmarker .task model.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--min-hand-confidence", type=float, default=0.5)
    parser.add_argument("--max-hands", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--swap-hand-labels",
        action="store_true",
        help="Swap model Left/Right labels when processing mirrored footage.",
    )
    parser.add_argument(
        "--fast-exit",
        action="store_true",
        help=(
            "After all outputs are flushed, skip slow MediaPipe telemetry "
            "shutdown. Intended for command-line batch processing."
        ),
    )
    parser.add_argument(
        "--running-mode", choices=("video", "image"), default="video"
    )
    return parser.parse_args()


def landmark_to_dict(landmark, width, height):
    return {
        "x_norm": float(landmark.x),
        "y_norm": float(landmark.y),
        "z_norm": float(landmark.z),
        "x_px": float(landmark.x * width),
        "y_px": float(landmark.y * height),
        "visibility": float(landmark.visibility),
        "presence": float(landmark.presence),
        "in_frame": bool(0 <= landmark.x < 1 and 0 <= landmark.y < 1),
    }


def midpoint_to_dict(first, second, width, height):
    midpoint_x = (first.x + second.x) / 2
    midpoint_y = (first.y + second.y) / 2
    return {
        "x_norm": float(midpoint_x),
        "y_norm": float(midpoint_y),
        "z_norm": float((first.z + second.z) / 2),
        "x_px": float((first.x + second.x) * width / 2),
        "y_px": float((first.y + second.y) * height / 2),
        "visibility": float(min(first.visibility, second.visibility)),
        "presence": float(min(first.presence, second.presence)),
        "in_frame": bool(0 <= midpoint_x < 1 and 0 <= midpoint_y < 1),
    }


def hand_landmark_to_dict(landmark, world_landmark, width, height):
    values = {
        "x_norm": float(landmark.x),
        "y_norm": float(landmark.y),
        "z_norm": float(landmark.z),
        "x_px": float(landmark.x * width),
        "y_px": float(landmark.y * height),
        "in_frame": bool(0 <= landmark.x < 1 and 0 <= landmark.y < 1),
        "x_world": None,
        "y_world": None,
        "z_world": None,
    }
    if world_landmark is not None:
        values.update(
            {
                "x_world": float(world_landmark.x),
                "y_world": float(world_landmark.y),
                "z_world": float(world_landmark.z),
            }
        )
    return values


def normalize_hand_side(label, swap_labels):
    side = (label or "").strip().lower()
    if side not in {"left", "right"}:
        return None
    if swap_labels:
        return "right" if side == "left" else "left"
    return side


def extract_detected_hands(result, width, height, swap_labels):
    hands = []
    for source_index, landmarks in enumerate(result.hand_landmarks):
        categories = (
            result.handedness[source_index]
            if source_index < len(result.handedness)
            else []
        )
        category = categories[0] if categories else None
        raw_label = category.category_name if category else None
        score = float(category.score) if category else 0.0
        world_landmarks = (
            result.hand_world_landmarks[source_index]
            if source_index < len(result.hand_world_landmarks)
            else []
        )
        converted = []
        for landmark_id, landmark in enumerate(landmarks):
            world_landmark = (
                world_landmarks[landmark_id]
                if landmark_id < len(world_landmarks)
                else None
            )
            converted.append(
                {
                    "landmark_id": landmark_id,
                    "landmark_name": HAND_LANDMARK_NAMES[landmark_id],
                    **hand_landmark_to_dict(
                        landmark, world_landmark, width, height
                    ),
                }
            )
        hands.append(
            {
                "source_hand_index": source_index,
                "model_handedness": raw_label,
                "model_side": normalize_hand_side(raw_label, swap_labels),
                "handedness_score": score,
                "landmarks": converted,
            }
        )
    return hands


def assign_hand_sides(hands, pose_joints, width, height, min_confidence):
    if not hands:
        return {}

    pose_wrists = {}
    for joint in pose_joints:
        if joint["joint_name"] not in {"left_wrist", "right_wrist"}:
            continue
        if not (
            joint["detected"]
            and joint["in_frame"]
            and joint["visibility"] >= min_confidence
        ):
            continue
        side = "left" if joint["joint_name"].startswith("left") else "right"
        pose_wrists[side] = (joint["x_px"], joint["y_px"])

    hand_wrists = {
        index: (hand["landmarks"][0]["x_px"], hand["landmarks"][0]["y_px"])
        for index, hand in enumerate(hands)
        if hand["landmarks"]
    }
    max_pose_distance = math.hypot(width, height) * 0.15
    assigned = {}
    used_hands = set()

    def distance(hand_index, side):
        hand_x, hand_y = hand_wrists[hand_index]
        pose_x, pose_y = pose_wrists[side]
        return math.hypot(hand_x - pose_x, hand_y - pose_y)

    hand_indexes = list(hand_wrists)
    if len(hand_indexes) >= 2 and set(pose_wrists) == {"left", "right"}:
        first, second = hand_indexes[:2]
        direct = distance(first, "left") + distance(second, "right")
        crossed = distance(first, "right") + distance(second, "left")
        pairs = (
            [(first, "left"), (second, "right")]
            if direct <= crossed
            else [(first, "right"), (second, "left")]
        )
        for hand_index, side in pairs:
            if distance(hand_index, side) <= max_pose_distance:
                assigned[side] = (hand_index, "pose_wrist")
                used_hands.add(hand_index)
    elif pose_wrists:
        candidates = sorted(
            (
                distance(hand_index, side),
                hand_index,
                side,
            )
            for hand_index in hand_indexes
            for side in pose_wrists
        )
        for wrist_distance, hand_index, side in candidates:
            if wrist_distance > max_pose_distance:
                continue
            if hand_index in used_hands or side in assigned:
                continue
            assigned[side] = (hand_index, "pose_wrist")
            used_hands.add(hand_index)

    remaining = sorted(
        (index for index in range(len(hands)) if index not in used_hands),
        key=lambda index: hands[index]["handedness_score"],
        reverse=True,
    )
    for hand_index in list(remaining):
        preferred_side = hands[hand_index]["model_side"]
        if preferred_side and preferred_side not in assigned:
            assigned[preferred_side] = (hand_index, "model_handedness")
            used_hands.add(hand_index)

    remaining = [index for index in remaining if index not in used_hands]
    free_sides = [side for side in ("left", "right") if side not in assigned]
    for hand_index, side in zip(remaining, free_sides):
        assigned[side] = (hand_index, "unoccupied_side_fallback")
        used_hands.add(hand_index)

    slots = {}
    for side, (hand_index, association_method) in assigned.items():
        hand = dict(hands[hand_index])
        hand["hand_side"] = side
        hand["association_method"] = association_method
        slots[side] = hand
    return slots


def draw_upper_skeleton(frame, joints, min_confidence):
    usable = {
        joint["joint_id"]: joint
        for joint in joints
        if joint["detected"]
        and joint["in_frame"]
        and joint["visibility"] >= min_confidence
    }

    for start_id, end_id in UPPER_CONNECTIONS:
        if start_id not in usable or end_id not in usable:
            continue
        start = usable[start_id]
        end = usable[end_id]
        start_point = (round(start["x_px"]), round(start["y_px"]))
        end_point = (round(end["x_px"]), round(end["y_px"]))
        cv2.line(frame, start_point, end_point, (50, 220, 255), 3, cv2.LINE_AA)

    for joint_id, joint in usable.items():
        point = (round(joint["x_px"]), round(joint["y_px"]))
        if "left" in joint["joint_name"]:
            color = (70, 220, 90)
        elif "right" in joint["joint_name"]:
            color = (70, 130, 255)
        else:
            color = (50, 220, 255)
        cv2.circle(frame, point, 6, color, -1, cv2.LINE_AA)
        cv2.circle(frame, point, 8, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            str(joint_id),
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def draw_hand_skeleton(frame, hand_slots):
    colors = {
        "left": (235, 80, 220),
        "right": (30, 210, 255),
    }
    for side in ("left", "right"):
        hand = hand_slots.get(side)
        if not hand:
            continue
        usable = {
            landmark["landmark_id"]: landmark
            for landmark in hand["landmarks"]
            if landmark["in_frame"]
        }
        color = colors[side]
        for start_id, end_id in HAND_CONNECTIONS:
            if start_id not in usable or end_id not in usable:
                continue
            start = usable[start_id]
            end = usable[end_id]
            cv2.line(
                frame,
                (round(start["x_px"]), round(start["y_px"])),
                (round(end["x_px"]), round(end["y_px"])),
                color,
                2,
                cv2.LINE_AA,
            )
        for landmark_id, landmark in usable.items():
            radius = 5 if landmark_id == 0 else 3
            cv2.circle(
                frame,
                (round(landmark["x_px"]), round(landmark["y_px"])),
                radius,
                color,
                -1,
                cv2.LINE_AA,
            )
        wrist = usable.get(0)
        if wrist:
            cv2.putText(
                frame,
                f"{side[0].upper()} hand",
                (round(wrist["x_px"]) + 8, round(wrist["y_px"]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.input.is_file():
        raise FileNotFoundError(f"Input video not found: {args.input}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Pose model not found: {args.model}")
    hands_enabled = args.hand_model is not None
    if hands_enabled and not args.hand_model.is_file():
        raise FileNotFoundError(f"Hand model not found: {args.hand_model}")

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {args.input}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(
            f"Invalid video metadata: fps={fps}, width={width}, height={height}"
        )

    preview_path = args.output_dir / "skeleton_upper10_preview.mp4"
    preview_writer = cv2.VideoWriter(
        str(preview_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not preview_writer.isOpened():
        raise RuntimeError(f"Could not create preview video: {preview_path}")

    hands_preview_path = None
    hands_preview_writer = None
    if hands_enabled:
        hands_preview_path = (
            args.output_dir / "skeleton_upper10_hands_preview.mp4"
        )
        hands_preview_writer = cv2.VideoWriter(
            str(hands_preview_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not hands_preview_writer.isOpened():
            raise RuntimeError(
                f"Could not create hands preview video: {hands_preview_path}"
            )

    running_mode = (
        vision.RunningMode.VIDEO
        if args.running_mode == "video"
        else vision.RunningMode.IMAGE
    )
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.model)),
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=args.min_confidence,
        min_pose_presence_confidence=args.min_confidence,
        min_tracking_confidence=args.min_confidence,
        output_segmentation_masks=False,
    )
    hand_options = None
    if hands_enabled:
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(args.hand_model)
            ),
            running_mode=running_mode,
            num_hands=args.max_hands,
            min_hand_detection_confidence=args.min_hand_confidence,
            min_hand_presence_confidence=args.min_hand_confidence,
            min_tracking_confidence=args.min_hand_confidence,
        )

    raw_rows = []
    upper_rows = []
    hand_rows = []
    json_frames = []
    combined_json_frames = []
    detected_frames = 0
    frames_with_any_hand = 0
    left_hand_frames = 0
    right_hand_frames = 0
    detected_hands = 0
    association_counts = {}
    frame_index = 0

    with MediaPipeExitStack(skip_close=args.fast_exit) as stack:
        landmarker = stack.enter_context(
            vision.PoseLandmarker.create_from_options(options)
        )
        hand_landmarker = None
        if hands_enabled:
            hand_landmarker = stack.enter_context(
                vision.HandLandmarker.create_from_options(hand_options)
            )

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp_ms = round(frame_index * 1000 / fps)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            if args.running_mode == "video":
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
            else:
                result = landmarker.detect(mp_image)
            frame_joints = []

            if result.pose_landmarks:
                detected_frames += 1
                landmarks = result.pose_landmarks[0]

                for landmark_id, landmark in enumerate(landmarks):
                    values = landmark_to_dict(landmark, width, height)
                    raw_rows.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_ms": timestamp_ms,
                            "landmark_id": landmark_id,
                            "landmark_name": LANDMARK_NAMES[landmark_id],
                            **values,
                        }
                    )

                for joint_id, joint_name, source in UPPER_JOINTS:
                    if isinstance(source, tuple):
                        values = midpoint_to_dict(
                            landmarks[source[0]], landmarks[source[1]], width, height
                        )
                        source_name = f"midpoint({source[0]},{source[1]})"
                    else:
                        values = landmark_to_dict(landmarks[source], width, height)
                        source_name = str(source)
                    values["in_frame"] = bool(
                        0 <= values["x_px"] < width
                        and 0 <= values["y_px"] < height
                    )
                    joint = {
                        "joint_id": joint_id,
                        "joint_name": joint_name,
                        "source_landmark": source_name,
                        "detected": True,
                        **values,
                    }
                    frame_joints.append(joint)
                    upper_rows.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_ms": timestamp_ms,
                            **joint,
                        }
                    )
            else:
                for joint_id, joint_name, source in UPPER_JOINTS:
                    source_name = (
                        f"midpoint({source[0]},{source[1]})"
                        if isinstance(source, tuple)
                        else str(source)
                    )
                    joint = {
                        "joint_id": joint_id,
                        "joint_name": joint_name,
                        "source_landmark": source_name,
                        "detected": False,
                        "x_norm": None,
                        "y_norm": None,
                        "z_norm": None,
                        "x_px": None,
                        "y_px": None,
                        "visibility": 0.0,
                        "presence": 0.0,
                        "in_frame": False,
                    }
                    frame_joints.append(joint)
                    upper_rows.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_ms": timestamp_ms,
                            **joint,
                        }
                    )

            frame_hand_slots = {}
            frame_hands_json = []
            if hand_landmarker is not None:
                if args.running_mode == "video":
                    hand_result = hand_landmarker.detect_for_video(
                        mp_image, timestamp_ms
                    )
                else:
                    hand_result = hand_landmarker.detect(mp_image)
                hands = extract_detected_hands(
                    hand_result, width, height, args.swap_hand_labels
                )
                frame_hand_slots = assign_hand_sides(
                    hands,
                    frame_joints,
                    width,
                    height,
                    args.min_confidence,
                )

                if frame_hand_slots:
                    frames_with_any_hand += 1
                if "left" in frame_hand_slots:
                    left_hand_frames += 1
                if "right" in frame_hand_slots:
                    right_hand_frames += 1
                detected_hands += len(frame_hand_slots)

                for side in ("left", "right"):
                    hand = frame_hand_slots.get(side)
                    if hand:
                        association_method = hand["association_method"]
                        association_counts[association_method] = (
                            association_counts.get(association_method, 0) + 1
                        )
                        frame_hands_json.append(
                            {
                                "hand_side": side,
                                "detected": True,
                                "source_hand_index": hand["source_hand_index"],
                                "model_handedness": hand["model_handedness"],
                                "handedness_score": hand["handedness_score"],
                                "association_method": association_method,
                                "landmarks": hand["landmarks"],
                            }
                        )
                        for landmark in hand["landmarks"]:
                            hand_rows.append(
                                {
                                    "frame_index": frame_index,
                                    "timestamp_ms": timestamp_ms,
                                    "hand_side": side,
                                    "source_hand_index": hand[
                                        "source_hand_index"
                                    ],
                                    "landmark_id": landmark["landmark_id"],
                                    "landmark_name": landmark[
                                        "landmark_name"
                                    ],
                                    "detected": True,
                                    "model_handedness": hand[
                                        "model_handedness"
                                    ],
                                    "handedness_score": hand[
                                        "handedness_score"
                                    ],
                                    "association_method": association_method,
                                    **{
                                        key: landmark[key]
                                        for key in (
                                            "x_norm",
                                            "y_norm",
                                            "z_norm",
                                            "x_px",
                                            "y_px",
                                            "x_world",
                                            "y_world",
                                            "z_world",
                                            "in_frame",
                                        )
                                    },
                                }
                            )
                    else:
                        frame_hands_json.append(
                            {
                                "hand_side": side,
                                "detected": False,
                                "source_hand_index": None,
                                "model_handedness": None,
                                "handedness_score": 0.0,
                                "association_method": "missing",
                                "landmarks": [],
                            }
                        )
                        for landmark_id, landmark_name in enumerate(
                            HAND_LANDMARK_NAMES
                        ):
                            hand_rows.append(
                                {
                                    "frame_index": frame_index,
                                    "timestamp_ms": timestamp_ms,
                                    "hand_side": side,
                                    "source_hand_index": None,
                                    "landmark_id": landmark_id,
                                    "landmark_name": landmark_name,
                                    "detected": False,
                                    "model_handedness": None,
                                    "handedness_score": 0.0,
                                    "association_method": "missing",
                                    "x_norm": None,
                                    "y_norm": None,
                                    "z_norm": None,
                                    "x_px": None,
                                    "y_px": None,
                                    "x_world": None,
                                    "y_world": None,
                                    "z_world": None,
                                    "in_frame": False,
                                }
                            )

            draw_upper_skeleton(frame, frame_joints, args.min_confidence)
            cv2.putText(
                frame,
                f"Frame {frame_index:04d}  {timestamp_ms / 1000:.2f}s",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            preview_writer.write(frame)
            if hands_preview_writer is not None:
                hands_frame = frame.copy()
                draw_hand_skeleton(hands_frame, frame_hand_slots)
                hands_preview_writer.write(hands_frame)
            json_frames.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "detected": bool(result.pose_landmarks),
                    "joints": frame_joints,
                }
            )
            if hands_enabled:
                combined_json_frames.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_ms": timestamp_ms,
                        "pose_detected": bool(result.pose_landmarks),
                        "joints": frame_joints,
                        "hands": frame_hands_json,
                    }
                )
            frame_index += 1

    capture.release()
    preview_writer.release()
    if hands_preview_writer is not None:
        hands_preview_writer.release()

    write_csv(
        args.output_dir / "mediapipe_pose_full33.csv",
        [
            "frame_index",
            "timestamp_ms",
            "landmark_id",
            "landmark_name",
            "x_norm",
            "y_norm",
            "z_norm",
            "x_px",
            "y_px",
            "visibility",
            "presence",
            "in_frame",
        ],
        raw_rows,
    )
    write_csv(
        args.output_dir / "skeleton_upper10.csv",
        [
            "frame_index",
            "timestamp_ms",
            "joint_id",
            "joint_name",
            "source_landmark",
            "detected",
            "x_norm",
            "y_norm",
            "z_norm",
            "x_px",
            "y_px",
            "visibility",
            "presence",
            "in_frame",
        ],
        upper_rows,
    )
    if hands_enabled:
        write_csv(
            args.output_dir / "skeleton_hands42.csv",
            [
                "frame_index",
                "timestamp_ms",
                "hand_side",
                "source_hand_index",
                "landmark_id",
                "landmark_name",
                "detected",
                "model_handedness",
                "handedness_score",
                "association_method",
                "x_norm",
                "y_norm",
                "z_norm",
                "x_px",
                "y_px",
                "x_world",
                "y_world",
                "z_world",
                "in_frame",
            ],
            hand_rows,
        )

    metadata = {
        "schema_version": "1.0",
        "source_video": str(args.input),
        "model": str(args.model),
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_index,
        "expected_frame_count": frame_count,
        "detected_frames": detected_frames,
        "detection_rate": detected_frames / frame_index if frame_index else 0,
        "min_confidence": args.min_confidence,
        "running_mode": args.running_mode,
        "joints": [
            {
                "joint_id": joint_id,
                "joint_name": joint_name,
                "source_landmark": (
                    f"midpoint({source[0]},{source[1]})"
                    if isinstance(source, tuple)
                    else str(source)
                ),
            }
            for joint_id, joint_name, source in UPPER_JOINTS
        ],
        "connections": UPPER_CONNECTIONS,
        "frames": json_frames,
    }
    with (args.output_dir / "skeleton_upper10.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    if hands_enabled:
        combined_metadata = {
            "schema_version": "1.0",
            "source_video": str(args.input),
            "pose_model": str(args.model),
            "hand_model": str(args.hand_model),
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_index,
            "expected_frame_count": frame_count,
            "pose_detected_frames": detected_frames,
            "pose_detection_rate": (
                detected_frames / frame_index if frame_index else 0
            ),
            "frames_with_any_hand": frames_with_any_hand,
            "any_hand_detection_rate": (
                frames_with_any_hand / frame_index if frame_index else 0
            ),
            "left_hand_detected_frames": left_hand_frames,
            "right_hand_detected_frames": right_hand_frames,
            "detected_hands": detected_hands,
            "association_counts": association_counts,
            "min_pose_confidence": args.min_confidence,
            "min_hand_confidence": args.min_hand_confidence,
            "max_hands": args.max_hands,
            "swap_hand_labels": args.swap_hand_labels,
            "running_mode": args.running_mode,
            "pose_joints": [
                {
                    "joint_id": joint_id,
                    "joint_name": joint_name,
                    "source_landmark": (
                        f"midpoint({source[0]},{source[1]})"
                        if isinstance(source, tuple)
                        else str(source)
                    ),
                }
                for joint_id, joint_name, source in UPPER_JOINTS
            ],
            "pose_connections": UPPER_CONNECTIONS,
            "hand_landmarks": [
                {"landmark_id": index, "landmark_name": name}
                for index, name in enumerate(HAND_LANDMARK_NAMES)
            ],
            "hand_connections": HAND_CONNECTIONS,
            "frames": combined_json_frames,
        }
        with (args.output_dir / "skeleton_upper10_hands.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(combined_metadata, handle, ensure_ascii=False, indent=2)

    summary = {
        "frames": frame_index,
        "detected_frames": detected_frames,
        "detection_rate": round(metadata["detection_rate"], 4),
        "upper_rows": len(upper_rows),
        "raw_rows": len(raw_rows),
        "preview": str(preview_path),
    }
    if hands_enabled:
        summary.update(
            {
                "hand_rows": len(hand_rows),
                "frames_with_any_hand": frames_with_any_hand,
                "any_hand_detection_rate": round(
                    frames_with_any_hand / frame_index if frame_index else 0,
                    4,
                ),
                "left_hand_frames": left_hand_frames,
                "right_hand_frames": right_hand_frames,
                "detected_hands": detected_hands,
                "hands_preview": str(hands_preview_path),
                "hands_csv": str(
                    args.output_dir / "skeleton_hands42.csv"
                ),
                "hands_json": str(
                    args.output_dir / "skeleton_upper10_hands.json"
                ),
            }
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.fast_exit:
        os._exit(0)


if __name__ == "__main__":
    main()
