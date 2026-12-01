"""
物理实验骨架提取 + 物体识别 + 动作识别
- MediaPipe Pose(33点) + Hands(21×2点): 手部和胳膊精细骨架
- YOLOv8n: 物体检测 (COCO 80类)
- 手-物交互检测: 手是否接触/持有物体
- 动作识别: 喝水、接电话、拿东西等
输出:
  1. skeleton_data_with_objects_<video>.json  — 骨架+物体+动作
  2. skeleton_viz_with_objects_<video>.mp4    — 可视化视频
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

VIDEO_NAME = Path(VIDEO_PATH).stem
JSON_OUTPUT = OUTPUT_DIR / f"skeleton_data_with_objects_{VIDEO_NAME}.json"
VIZ_OUTPUT  = OUTPUT_DIR / f"skeleton_viz_with_objects_{VIDEO_NAME}.mp4"

STEP_FRAMES = 1
VIZ_ENABLE  = True

# YOLO 物体检测置信度
OBJ_CONF_THRESH = 0.35

# 手-物交互距离阈值（手部关键点与物体bbox的距离占图像对角线比例）
HAND_OBJ_DIST_RATIO = 0.08   # <8% 对角线 → 认为接触

# 动作识别阈值
DRINK_MOUTH_DIST_RATIO = 0.10  # 手到鼻子/嘴的距离 <10% 对角线 → 靠近头部
PHONE_EAR_DIST_RATIO = 0.12    # 手到耳朵的距离 <12% 对角线 → 靠近耳朵

# ============================================================
# 模型加载
# ============================================================

# --- MediaPipe Pose + Hands ---
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image as MPImage, ImageFormat as MPImageFormat
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

print("Loading MediaPipe models...")
pose_options = mp_vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "pose_landmarker.task")),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_poses=3,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)
print("  Pose Landmarker: OK")

hand_options = mp_vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)
print("  Hand Landmarker: OK")

# --- YOLOv8: 物体检测 ---
from ultralytics import YOLO
print("Loading YOLOv8n (object detection)...")
obj_model = YOLO('yolov8s.pt')  # small model, better accuracy
print("  YOLOv8n: OK")

# 我们关注的可交互物体（COCO class IDs）
INTEREST_CLASSES = {
    0: "person",
    39: "bottle",
    40: "wine_glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot_dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell_phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy_bear",
    78: "hair_drier",
    79: "toothbrush",
    84: "book",  # 重复但备用
}

# 动作定义
ACTION_RULES = {
    "drinking": {
        "objects": ["cup", "bottle", "wine_glass"],
        "body_parts": ["nose", "mouth_left", "mouth_right"],
        "description": "手拿水杯/瓶子靠近嘴部",
    },
    "on_phone": {
        "objects": ["cell_phone"],
        "body_parts": ["left_ear", "right_ear"],
        "description": "手拿手机靠近耳朵",
    },
    "holding_object": {
        "objects": [],  # 任何物体
        "body_parts": [],
        "description": "手接触物体",
    },
}

# ============================================================
# 关键点名称
# ============================================================
POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

ARM_INDICES = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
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
        "x": round(lm.x, 4), "y": round(lm.y, 4), "z": round(lm.z, 4),
        "px": round(lm.x * w, 1), "py": round(lm.y * h, 1),
        "visibility": round(float(vis), 4),
    }


def point_in_bbox(px, py, bbox, margin=10):
    """检查点是否在 bbox 内（可扩展 margin）"""
    x1, y1, x2, y2 = bbox
    return (x1 - margin) <= px <= (x2 + margin) and (y1 - margin) <= py <= (y2 + margin)


def point_to_bbox_dist(px, py, bbox):
    """点到 bbox 的最小距离"""
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return np.sqrt(dx**2 + dy**2)


# ============================================================
# 单帧提取
# ============================================================
def extract_frame(frame_bgr, frame_idx, w, h):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = MPImage(image_format=MPImageFormat.SRGB, data=frame_rgb)
    diag = np.sqrt(w**2 + h**2)

    result = {
        "frame": frame_idx,
        "persons": [],
        "objects": [],
        "actions": [],
    }

    # --- YOLO 物体检测 ---
    yolo_results = obj_model(frame_bgr, conf=OBJ_CONF_THRESH, verbose=False)
    detected_objects = []
    for r in yolo_results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            name = obj_model.names.get(cls_id, str(cls_id))

            obj_data = {
                "class_id": cls_id,
                "class_name": name,
                "confidence": round(conf, 4),
                "bbox": {
                    "x1": round(x1, 1), "y1": round(y1, 1),
                    "x2": round(x2, 1), "y2": round(y2, 1),
                },
                "center": {
                    "x": round((x1 + x2) / 2, 1),
                    "y": round((y1 + y2) / 2, 1),
                },
                "area": round((x2 - x1) * (y2 - y1), 1),
            }
            detected_objects.append(obj_data)
            result["objects"].append(obj_data)

    # --- MediaPipe Pose ---
    pose_result = pose_landmarker.detect(mp_image)
    pose_landmarks_list = pose_result.pose_landmarks

    # --- MediaPipe Hands ---
    hand_result = hand_landmarker.detect(mp_image)
    hand_landmarks_list = hand_result.hand_landmarks
    handedness_list = hand_result.handedness

    detected_hands = []
    if hand_landmarks_list:
        for i, hand_lms in enumerate(hand_landmarks_list):
            side = handedness_list[i][0].category_name
            detected_hands.append((side, hand_lms))

    # --- 构造人物数据 ---
    if pose_landmarks_list:
        for p_idx, pose_lms in enumerate(pose_landmarks_list):
            person = {
                "person_id": p_idx,
                "pose": {},
                "arm_keypoints": {},
                "left_hand": None,
                "right_hand": None,
                "interactions": [],
            }
            for i, name in enumerate(POSE_NAMES):
                person["pose"][name] = lm_to_dict(pose_lms[i], w, h)
            for name, idx in ARM_INDICES.items():
                person["arm_keypoints"][name] = lm_to_dict(pose_lms[idx], w, h)
            result["persons"].append(person)

        # --- 手-人匹配 ---
        for hand_side, hand_lms in detected_hands:
            pose_wrist_name = f"{'left' if hand_side == 'Left' else 'right'}_wrist"
            hand_wrist = hand_lms[0]

            best_person, best_dist = None, float("inf")
            for person in result["persons"]:
                pw = person["arm_keypoints"].get(pose_wrist_name)
                if pw and pw.get("visibility", 0) > 0.5:
                    dist = (hand_wrist.x * w - pw["px"])**2 + (hand_wrist.y * h - pw["py"])**2
                    if dist < best_dist:
                        best_dist = dist
                        best_person = person

            max_dist = diag * 0.3  # 30% of diagonal
            hand_data = {}
            for j, name in enumerate(HAND_NAMES):
                hand_data[name] = lm_to_dict(hand_lms[j], w, h)

            target = best_person if (best_person and best_dist < max_dist**2) else None
            if target is None:
                target = result["persons"][0] if result["persons"] else None
                if target is None:
                    target = {"person_id": 99, "pose": {}, "arm_keypoints": {},
                              "left_hand": None, "right_hand": None, "interactions": []}
                    result["persons"].append(target)

            hand_key = "left_hand" if hand_side == "Left" else "right_hand"
            target[hand_key] = hand_data

    elif detected_hands:
        person = {"person_id": 0, "pose": {}, "arm_keypoints": {},
                  "left_hand": None, "right_hand": None, "interactions": []}
        for hand_side, hand_lms in detected_hands:
            hand_data = {}
            for j, name in enumerate(HAND_NAMES):
                hand_data[name] = lm_to_dict(hand_lms[j], w, h)
            hand_key = "left_hand" if hand_side == "Left" else "right_hand"
            person[hand_key] = hand_data
        result["persons"].append(person)

    # --- 手-物交互检测 ---
    for person in result["persons"]:
        for hand_side, hand_key in [("left", "left_hand"), ("right", "right_hand")]:
            hand = person.get(hand_key)
            if not hand:
                continue

            # 取手部的关键点（腕+指尖）
            hand_points = [hand.get(k) for k in ["wrist", "index_finger_tip",
                           "middle_finger_tip", "thumb_tip"] if hand.get(k)]

            for obj in detected_objects:
                if obj["class_name"] == "person":
                    continue  # 略过人本身

                bbox = (obj["bbox"]["x1"], obj["bbox"]["y1"],
                        obj["bbox"]["x2"], obj["bbox"]["y2"])

                # 检查手部关键点是否在物体附近
                touching_count = 0
                for hp in hand_points:
                    d = point_to_bbox_dist(hp["px"], hp["py"], bbox)
                    if d < diag * HAND_OBJ_DIST_RATIO:
                        touching_count += 1

                if touching_count >= 2:  # 至少2个关键点靠近物体
                    interaction = {
                        "type": "holding",
                        "hand": hand_side,
                        "object_class": obj["class_name"],
                        "object_name": obj["class_name"],
                        "object_bbox": obj["bbox"],
                        "touching_keypoints": touching_count,
                    }
                    person["interactions"].append(interaction)

        # --- 动作识别 ---
        pose = person.get("pose", {})
        interactions = person.get("interactions", [])
        if not interactions:
            continue

        nose = pose.get("nose", {})
        mouth_l = pose.get("mouth_left", {})
        mouth_r = pose.get("mouth_right", {})
        left_ear = pose.get("left_ear", {})
        right_ear = pose.get("right_ear", {})

        for interaction in interactions:
            obj_name = interaction["object_name"]
            hand_side = interaction["hand"]

            # 取该手手腕位置
            hand_key = f"{hand_side}_hand"
            hand = person.get(hand_key, {})
            wrist = hand.get("wrist", {}) if hand else {}
            wrist_px, wrist_py = wrist.get("px", 0), wrist.get("py", 0)

            # --- 规则: 喝水 ---
            if obj_name in ["cup", "bottle", "wine_glass"]:
                # 检查手腕是否靠近嘴/鼻子
                for mouth_pt in [nose, mouth_l, mouth_r]:
                    mp_x, mp_y = mouth_pt.get("px", 0), mouth_pt.get("py", 0)
                    if mp_x > 0 and mp_y > 0:
                        d = np.sqrt((wrist_px - mp_x)**2 + (wrist_py - mp_y)**2)
                        if d < diag * DRINK_MOUTH_DIST_RATIO:
                            action = {
                                "type": "drinking",
                                "hand": hand_side,
                                "object": obj_name,
                                "confidence": "high" if d < diag * 0.06 else "medium",
                            }
                            if action not in result["actions"]:
                                result["actions"].append(action)

            # --- 规则: 打电话 ---
            if obj_name in ["cell_phone"]:
                for ear_pt in [left_ear, right_ear]:
                    ex, ey = ear_pt.get("px", 0), ear_pt.get("py", 0)
                    if ex > 0 and ey > 0:
                        d = np.sqrt((wrist_px - ex)**2 + (wrist_py - ey)**2)
                        if d < diag * PHONE_EAR_DIST_RATIO:
                            action = {
                                "type": "on_phone",
                                "hand": hand_side,
                                "object": obj_name,
                                "confidence": "high" if d < diag * 0.08 else "medium",
                            }
                            if action not in result["actions"]:
                                result["actions"].append(action)

            # --- 通用: 持有物体 ---
            action = {
                "type": "holding_object",
                "hand": hand_side,
                "object": obj_name,
            }
            if action not in result["actions"]:
                result["actions"].append(action)

    return result


# ============================================================
# 可视化
# ============================================================
def draw_all(image, frame_data):
    h, w = image.shape[:2]
    diag = np.sqrt(w**2 + h**2)

    # ---- 物体检测框 ----
    for obj in frame_data.get("objects", []):
        if obj["class_name"] == "person":
            continue
        b = obj["bbox"]
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        label = f"{obj['class_name']} {obj['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 100, 100), 2)
        cv2.putText(image, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)

    # ---- 动作标签 ----
    y_offset = 30
    for action in frame_data.get("actions", []):
        action_type = action["type"]
        obj_name = action.get("object", "")
        conf = action.get("confidence", "")

        color_map = {
            "drinking": (0, 255, 255),
            "on_phone": (255, 200, 0),
            "holding_object": (200, 200, 200),
        }
        color = color_map.get(action_type, (255, 255, 255))

        label_map = {
            "drinking": f"DRINKING [{obj_name}] {conf}",
            "on_phone": f"ON PHONE [{obj_name}] {conf}",
            "holding_object": f"HOLDING [{obj_name}]",
        }
        label = label_map.get(action_type, action_type)

        cv2.putText(image, label, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_offset += 28

    # ---- 骨架（简化版）----
    for person in frame_data.get("persons", []):
        pose = person.get("pose", {})

        # 手臂连线(黄)
        arm_conns = [
            ("left_shoulder","left_elbow"), ("left_elbow","left_wrist"),
            ("right_shoulder","right_elbow"), ("right_elbow","right_wrist"),
            ("left_shoulder","right_shoulder"),
        ]
        for a, b in arm_conns:
            pa, pb = pose.get(a), pose.get(b)
            if pa and pb and pa.get("visibility",0)>0.5 and pb.get("visibility",0)>0.5:
                cv2.line(image, (int(pa["px"]), int(pa["py"])),
                         (int(pb["px"]), int(pb["py"])), (0, 255, 255), 3)

        for name in ARM_INDICES:
            pt = pose.get(name)
            if pt and pt.get("visibility",0)>0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 5, (0,255,255), -1)

        # 其他连线(灰)
        other = [
            ("nose","left_eye_inner"),("nose","right_eye_inner"),
            ("left_shoulder","left_hip"),("right_shoulder","right_hip"),
            ("left_hip","right_hip"),("left_hip","left_knee"),
            ("right_hip","right_knee"),("left_knee","left_ankle"),
            ("right_knee","right_ankle"),
        ]
        for a, b in other:
            pa, pb = pose.get(a), pose.get(b)
            if pa and pb and pa.get("visibility",0)>0.5 and pb.get("visibility",0)>0.5:
                cv2.line(image, (int(pa["px"]), int(pa["py"])),
                         (int(pb["px"]), int(pb["py"])), (128,128,128), 1)

        # 手部
        hand_conns = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                      (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
                      (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
        for side, hk in [("left","left_hand"),("right","right_hand")]:
            hand = person.get(hk)
            if not hand: continue
            color = (0,255,0) if side=="left" else (0,200,255)
            for a,b in hand_conns:
                pa, pb = hand.get(HAND_NAMES[a]), hand.get(HAND_NAMES[b])
                if pa and pb:
                    cv2.line(image, (int(pa["px"]), int(pa["py"])),
                             (int(pb["px"]), int(pb["py"])), color, 2)
            for name, pt in hand.items():
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 3, color, -1)

            # 手-物交互高亮：如果持有物体，用红色圈标手腕
            for inter in person.get("interactions", []):
                if inter["hand"] == side:
                    wrist = hand.get("wrist")
                    if wrist:
                        cv2.circle(image, (int(wrist["px"]), int(wrist["py"])),
                                   18, (0, 0, 255), 3)
                        cv2.putText(image, f"HOLD:{inter['object_name']}",
                                    (int(wrist["px"])+20, int(wrist["py"])-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)

        # 喝水高亮：嘴部画圈
        for action in frame_data.get("actions", []):
            if action["type"] == "drinking":
                nose_pt = pose.get("nose")
                if nose_pt:
                    cv2.circle(image, (int(nose_pt["px"]), int(nose_pt["py"])),
                               25, (0, 255, 255), 3)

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
    print(f"Models: MediaPipe Pose+Hands + YOLOv8n (80-class objects)")
    print(f"Actions: drinking / on_phone / holding_object")
    print(f"Output:")
    print(f"  JSON -> {JSON_OUTPUT}")
    if VIZ_ENABLE:
        print(f"  Video -> {VIZ_OUTPUT}")
    print()

    viz_writer = None
    if VIZ_ENABLE:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        viz_writer = cv2.VideoWriter(str(VIZ_OUTPUT), fourcc, fps / STEP_FRAMES, (w, h))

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
            vis = draw_all(frame.copy(), frame_data)
            viz_writer.write(vis)

        processed += 1
        if processed % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / processed * (process_frames - processed)
            recent = all_frames[-50:]
            n_pose = sum(1 for f in recent if f["persons"] and f["persons"][0].get("pose"))
            n_hands = sum(1 for f in recent if f["persons"] and
                          (f["persons"][0].get("left_hand") or f["persons"][0].get("right_hand")))
            n_objs = sum(len(f.get("objects", [])) for f in recent)
            n_actions = sum(len(f.get("actions", [])) for f in recent)
            print(f"  [{processed:5d}/{process_frames}] "
                  f"pose:{n_pose}/50 hand:{n_hands}/50 "
                  f"obj:{n_objs:3d} act:{n_actions:2d} | "
                  f"{processed/elapsed:.1f}fps ETA:{eta:.0f}s")

        frame_idx += 1

    cap.release()
    if viz_writer:
        viz_writer.release()

    elapsed = time.time() - t0
    print(f"\nDone! {elapsed:.1f}s ({process_frames/elapsed:.1f} FPS)")

    # 统计
    frames_with_pose = sum(1 for f in all_frames if f["persons"] and f["persons"][0].get("pose"))
    frames_with_hands = sum(1 for f in all_frames if f["persons"] and
                            (f["persons"][0].get("left_hand") or f["persons"][0].get("right_hand")))
    frames_with_objects = sum(1 for f in all_frames if f["objects"])
    frames_with_actions = sum(1 for f in all_frames if f["actions"])

    # 统计动作类型
    action_counts = {}
    object_counts = {}
    for f in all_frames:
        for a in f.get("actions", []):
            t = a["type"]
            action_counts[t] = action_counts.get(t, 0) + 1
        for o in f.get("objects", []):
            n = o["class_name"]
            object_counts[n] = object_counts.get(n, 0) + 1

    print(f"\n--- Results ---")
    print(f"Frames with pose:    {frames_with_pose}/{process_frames} ({frames_with_pose/process_frames*100:.1f}%)")
    print(f"Frames with hands:   {frames_with_hands}/{process_frames} ({frames_with_hands/process_frames*100:.1f}%)")
    print(f"Frames with objects: {frames_with_objects}/{process_frames} ({frames_with_objects/process_frames*100:.1f}%)")
    print(f"Frames with actions: {frames_with_actions}/{process_frames} ({frames_with_actions/process_frames*100:.1f}%)")

    print(f"\nObject detections (top 10):")
    for name, cnt in sorted(object_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {name:20s}: {cnt:5d}")

    print(f"\nAction detections:")
    for name, cnt in sorted(action_counts.items(), key=lambda x: -x[1]):
        print(f"  {name:20s}: {cnt:5d}")

    # 保存 JSON
    print("\nSaving JSON...")
    output = {
        "video": {"path": VIDEO_PATH, "width": w, "height": h,
                   "fps": fps, "total_frames": total_frames},
        "processing": {
            "models": "MediaPipe Pose(33) + Hands(21x2) + YOLOv8n(80-class)",
            "actions": list(ACTION_RULES.keys()),
            "step_frames": STEP_FRAMES,
            "processed_frames": process_frames,
        },
        "landmark_names": {"pose": POSE_NAMES, "hand": HAND_NAMES},
        "statistics": {
            "objects": object_counts,
            "actions": action_counts,
        },
        "frames": all_frames,
    }
    with open(JSON_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    print(f"JSON saved: {JSON_OUTPUT} ({JSON_OUTPUT.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
