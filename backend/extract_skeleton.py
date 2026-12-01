"""
物理实验骨架提取 —— MediaPipe Pose (33点) + MediaPipe Hands (21×2点)
重点：手部精细 + 胳膊高亮，其他部位稀疏化
输出：
  1. skeleton_data.json  — 逐帧关键点
  2. skeleton_viz.mp4    — 可视化视频
"""

import json
import os
import time
import cv2
import numpy as np
from pathlib import Path

# ============================================================
# 配置
# ============================================================
_BASE = Path(__file__).resolve().parent
VIDEO_PATH = os.environ.get("LAB_SKELETON_VIDEO", str(_BASE / "sample_video.mp4"))
OUTPUT_DIR = Path(os.environ.get("LAB_OUTPUT_DIR", str(_BASE / "output")))
MODEL_DIR  = Path(os.environ.get("LAB_MODEL_DIR", str(_BASE / "models" / "skeleton_models")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 用视频文件名作后缀，避免覆盖之前的提取结果
VIDEO_NAME = Path(VIDEO_PATH).stem  # WeChat_20260723152240
JSON_OUTPUT = OUTPUT_DIR / f"skeleton_data_{VIDEO_NAME}.json"
VIZ_OUTPUT  = OUTPUT_DIR / f"skeleton_viz_{VIDEO_NAME}.mp4"

STEP_FRAMES = 1       # 每隔 N 帧取一次
VIZ_ENABLE  = True    # 是否生成可视化视频

# ============================================================
# MediaPipe 模型加载
# ============================================================
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image as MPImage
from mediapipe.tasks.python.vision.core.image import ImageFormat as MPImageFormat
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

print("Loading MediaPipe models...")

# --- Pose Landmarker (33 关键点) ---
pose_options = mp_vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "pose_landmarker.task")),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_poses=3,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)
print("  Pose Landmarker: OK (33 keypoints)")

# --- Hand Landmarker (每手 21 关键点) ---
hand_options = mp_vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)
print("  Hand Landmarker: OK (21×2 keypoints)")

# ============================================================
# 关键点定义
# ============================================================
POSE_NAMES = [
    "nose",                    # 0
    "left_eye_inner",          # 1
    "left_eye",                # 2
    "left_eye_outer",          # 3
    "right_eye_inner",         # 4
    "right_eye",               # 5
    "right_eye_outer",         # 6
    "left_ear",                # 7
    "right_ear",               # 8
    "mouth_left",              # 9
    "mouth_right",             # 10
    "left_shoulder",           # 11
    "right_shoulder",          # 12
    "left_elbow",              # 13
    "right_elbow",             # 14
    "left_wrist",              # 15
    "right_wrist",             # 16
    "left_pinky",              # 17
    "right_pinky",             # 18
    "left_index",              # 19
    "right_index",             # 20
    "left_thumb",              # 21
    "right_thumb",             # 22
    "left_hip",                # 23
    "right_hip",               # 24
    "left_knee",               # 25
    "right_knee",              # 26
    "left_ankle",              # 27
    "right_ankle",             # 28
    "left_heel",               # 29
    "right_heel",              # 30
    "left_foot_index",         # 31
    "right_foot_index",        # 32
]

# 手臂重点索引
ARM_INDICES = {
    "left_shoulder": 11,  "right_shoulder": 12,
    "left_elbow": 13,     "right_elbow": 14,
    "left_wrist": 15,     "right_wrist": 16,
}

HAND_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]


def lm_to_dict(lm, w, h):
    vis = getattr(lm, "visibility", None)
    if vis is None:
        vis = 1.0
    return {
        "x": round(lm.x, 4),
        "y": round(lm.y, 4),
        "z": round(lm.z, 4),
        "px": round(lm.x * w, 1),
        "py": round(lm.y * h, 1),
        "visibility": round(float(vis), 4),
    }


# ============================================================
# 提取
# ============================================================
def extract_frame(frame_bgr, frame_idx, w, h):
    """一帧提取 Pose + Hands"""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = MPImage(image_format=MPImageFormat.SRGB, data=frame_rgb)

    result = {"frame": frame_idx, "persons": []}

    # --- Pose ---
    pose_result = pose_landmarker.detect(mp_image)
    pose_landmarks_list = pose_result.pose_landmarks  # list of NormalizedLandmark list

    # --- Hands ---
    hand_result = hand_landmarker.detect(mp_image)
    hand_landmarks_list = hand_result.hand_landmarks
    handedness_list = hand_result.handedness

    # 将手部 landmark 收集起来（待匹配）
    detected_hands = []  # [(handedness_str, hand_lms), ...]
    if hand_landmarks_list:
        for i, hand_lms in enumerate(hand_landmarks_list):
            handedness = handedness_list[i][0]
            side = handedness.category_name  # "Left" / "Right"
            detected_hands.append((side, hand_lms))

    # 构造每人的数据
    if pose_landmarks_list:
        for p_idx, pose_lms in enumerate(pose_landmarks_list):
            person = {
                "person_id": p_idx,
                "pose": {},
                "arm_keypoints": {},
                "left_hand": None,
                "right_hand": None,
            }

            # 33 个 Pose 关键点
            for i, name in enumerate(POSE_NAMES):
                lm = pose_lms[i]
                person["pose"][name] = lm_to_dict(lm, w, h)

            # 手臂子集
            for name, idx in ARM_INDICES.items():
                lm = pose_lms[idx]
                person["arm_keypoints"][name] = lm_to_dict(lm, w, h)

            result["persons"].append(person)

        # --- 手部匹配：按手腕距离分配到最近的人 ---
        for hand_side, hand_lms in detected_hands:
            # 该手对应的 Pose 手腕名（注意：手的 handedness 与 Pose 中左右一致）
            pose_wrist_name = f"{'left' if hand_side == 'Left' else 'right'}_wrist"
            hand_wrist = hand_lms[0]  # 手部 index 0 = wrist

            best_person = None
            best_dist = float("inf")
            for person in result["persons"]:
                pw = person["arm_keypoints"].get(pose_wrist_name)
                if pw and pw.get("visibility", 0) > 0.5:
                    dist = (hand_wrist.x * w - pw["px"]) ** 2 + (hand_wrist.y * h - pw["py"]) ** 2
                    if dist < best_dist:
                        best_dist = dist
                        best_person = person

            # 如果找到了匹配的人，且距离合理（<图像对角线30%），分配手部
            max_dist = (w**2 + h**2) * 0.09  # 30% of diagonal, squared
            if best_person is not None and best_dist < max_dist:
                hand_data = {}
                for j, name in enumerate(HAND_NAMES):
                    lm = hand_lms[j]
                    hand_data[name] = lm_to_dict(lm, w, h)
                hand_key = "left_hand" if hand_side == "Left" else "right_hand"
                best_person[hand_key] = hand_data
            else:
                # 手部没匹配到任何人，添加到新的人或第一个人
                target = result["persons"][0] if result["persons"] else None
                if target is None:
                    target = {
                        "person_id": 99,
                        "pose": {},
                        "arm_keypoints": {},
                        "left_hand": None,
                        "right_hand": None,
                    }
                    result["persons"].append(target)
                hand_data = {}
                for j, name in enumerate(HAND_NAMES):
                    lm = hand_lms[j]
                    hand_data[name] = lm_to_dict(lm, w, h)
                hand_key = "left_hand" if hand_side == "Left" else "right_hand"
                target[hand_key] = hand_data

    elif detected_hands:
        # 没有 Pose 但有 Hands
        person = {
            "person_id": 0,
            "pose": {},
            "arm_keypoints": {},
            "left_hand": None,
            "right_hand": None,
        }
        for hand_side, hand_lms in detected_hands:
            hand_data = {}
            for j, name in enumerate(HAND_NAMES):
                lm = hand_lms[j]
                hand_data[name] = lm_to_dict(lm, w, h)
            hand_key = "left_hand" if hand_side == "Left" else "right_hand"
            person[hand_key] = hand_data
        result["persons"].append(person)

    return result


# ============================================================
# 可视化
# ============================================================
def draw_skeleton(image, frame_data):
    """手臂高亮 + 手部精细 + 其他稀疏"""
    h, w = image.shape[:2]

    for person in frame_data["persons"]:
        pose = person.get("pose", {})

        # ---- Pose 骨架 ----

        # 手臂连线 (黄色粗线)
        arm_connections = [
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            ("left_shoulder", "right_shoulder"),
        ]
        for a_name, b_name in arm_connections:
            a = pose.get(a_name)
            b = pose.get(b_name)
            if a and b and a.get("visibility", 0) > 0.5 and b.get("visibility", 0) > 0.5:
                cv2.line(image,
                         (int(a["px"]), int(a["py"])),
                         (int(b["px"]), int(b["py"])),
                         (0, 255, 255), 3)

        # 手臂关键点 (大黄圆)
        for name in ARM_INDICES:
            pt = pose.get(name)
            if pt and pt.get("visibility", 0) > 0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 6, (0, 255, 255), -1)

        # 其他连线 (灰色细线)
        other_connections = [
            ("nose", "left_eye_inner"), ("nose", "right_eye_inner"),
            ("left_eye_inner", "left_eye"), ("left_eye", "left_eye_outer"),
            ("right_eye_inner", "right_eye"), ("right_eye", "right_eye_outer"),
            ("left_eye", "left_ear"), ("right_eye", "right_ear"),
            ("mouth_left", "mouth_right"),
            ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"),
            ("left_hip", "left_knee"), ("right_hip", "right_knee"),
            ("left_knee", "left_ankle"), ("right_knee", "right_ankle"),
            ("left_ankle", "left_heel"), ("right_ankle", "right_heel"),
            ("left_heel", "left_foot_index"), ("right_heel", "right_foot_index"),
        ]
        for a_name, b_name in other_connections:
            a = pose.get(a_name)
            b = pose.get(b_name)
            if a and b and a.get("visibility", 0) > 0.5 and b.get("visibility", 0) > 0.5:
                cv2.line(image,
                         (int(a["px"]), int(a["py"])),
                         (int(b["px"]), int(b["py"])),
                         (128, 128, 128), 1)

        # 其他关键点 (小灰圆)
        for name, pt in pose.items():
            if name not in ARM_INDICES and pt.get("visibility", 0) > 0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 3, (180, 180, 180), -1)

        # ---- Hand 骨架 ----
        hand_connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),           # 拇指
            (0, 5), (5, 6), (6, 7), (7, 8),           # 食指
            (0, 9), (9, 10), (10, 11), (11, 12),      # 中指
            (0, 13), (13, 14), (14, 15), (15, 16),    # 无名指
            (0, 17), (17, 18), (18, 19), (19, 20),    # 小指
            (5, 9), (9, 13), (13, 17),                # 手掌横连线
        ]

        for hand_side, hand_data in [("left_hand", "left"), ("right_hand", "right")]:
            hand = person.get(hand_side)
            if not hand:
                continue

            is_left = (hand_data == "left")
            color = (0, 255, 0) if is_left else (0, 200, 255)  # 左手绿 / 右手橙

            for a_idx, b_idx in hand_connections:
                a = hand.get(HAND_NAMES[a_idx])
                b = hand.get(HAND_NAMES[b_idx])
                if a and b:
                    cv2.line(image,
                             (int(a["px"]), int(a["py"])),
                             (int(b["px"]), int(b["py"])), color, 2)

            for name, pt in hand.items():
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 3, color, -1)

            # 手腕 → 肘连线
            wrist = hand.get("wrist")
            elbow_key = f"{hand_data}_elbow"
            elbow = pose.get(elbow_key)
            if wrist and elbow and elbow.get("visibility", 0) > 0.5:
                cv2.line(image,
                         (int(wrist["px"]), int(wrist["py"])),
                         (int(elbow["px"]), int(elbow["py"])),
                         (255, 255, 255), 2)

    return image


# ============================================================
# 主流程
# ============================================================
def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    process_frames = total_frames // STEP_FRAMES

    print(f"\nVideo: {w}x{h}, {fps:.1f}fps, {total_frames} frames")
    print(f"Processing: every {STEP_FRAMES} frame(s) -> {process_frames} frames")
    print(f"Model: MediaPipe Pose(33 pts) + Hands(21×2 pts)")
    print(f"Output:")
    print(f"  JSON -> {JSON_OUTPUT}")
    if VIZ_ENABLE:
        print(f"  Video -> {VIZ_OUTPUT}")
    print()

    # 视频写入器
    viz_writer = None
    if VIZ_ENABLE:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        viz_writer = cv2.VideoWriter(
            str(VIZ_OUTPUT), fourcc, fps / STEP_FRAMES, (w, h)
        )

    all_frames = []
    frame_idx = 0
    processed = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % STEP_FRAMES != 0:
            frame_idx += 1
            continue

        frame_data = extract_frame(frame, frame_idx, w, h)
        all_frames.append(frame_data)

        if VIZ_ENABLE:
            vis = draw_skeleton(frame.copy(), frame_data)
            viz_writer.write(vis)

        processed += 1
        if processed % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / processed * (process_frames - processed)
            recent = all_frames[-50:]
            n_pose = sum(1 for f in recent if f["persons"] and f["persons"][0]["pose"])
            n_hands = sum(1 for f in recent
                          if f["persons"] and (f["persons"][0].get("left_hand")
                                               or f["persons"][0].get("right_hand")))
            print(f"  [{processed:5d}/{process_frames}] "
                  f"pose:{n_pose}/50 hand:{n_hands}/50 | "
                  f"speed:{processed/elapsed:.1f}fps | "
                  f"ETA:{eta:.0f}s")

        frame_idx += 1

    cap.release()
    if viz_writer:
        viz_writer.release()

    elapsed = time.time() - t0
    print(f"\nDone! {elapsed:.1f}s ({process_frames/elapsed:.1f} FPS)")

    # 统计
    frames_with_pose = sum(1 for f in all_frames if f["persons"] and f["persons"][0]["pose"])
    frames_with_hands = sum(1 for f in all_frames
                            if f["persons"] and (f["persons"][0].get("left_hand")
                                                 or f["persons"][0].get("right_hand")))
    avg_persons = sum(len(f["persons"]) for f in all_frames) / len(all_frames)

    print(f"Frames with pose:  {frames_with_pose}/{process_frames} ({frames_with_pose/process_frames*100:.1f}%)")
    print(f"Frames with hands: {frames_with_hands}/{process_frames} ({frames_with_hands/process_frames*100:.1f}%)")
    print(f"Avg persons/frame: {avg_persons:.2f}")

    # 保存 JSON
    print("Saving JSON...")
    output = {
        "video": {
            "path": VIDEO_PATH,
            "width": w, "height": h,
            "fps": fps, "total_frames": total_frames,
        },
        "processing": {
            "model": "MediaPipe Pose (33 pts) + Hands (21×2 pts)",
            "step_frames": STEP_FRAMES,
            "processed_frames": process_frames,
        },
        "landmark_names": {
            "pose": POSE_NAMES,
            "arm_focus": list(ARM_INDICES.keys()),
            "hand": HAND_NAMES,
        },
        "frames": all_frames,
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    print(f"JSON saved: {JSON_OUTPUT} ({JSON_OUTPUT.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
