"""
物理实验骨架+物体+动作 实时检测系统
支持:
  1. 视频文件分析
  2. 摄像头实时录制

用法:
  python extract_realtime.py                  # 摄像头实时模式
  python extract_realtime.py --video <path>   # 视频文件模式
  python extract_realtime.py --cam 0          # 指定摄像头编号

模型: MediaPipe Pose(33点) + Hands(21x2点) + YOLOv8n(80类物体)
"""

import json
import os
import time
import argparse
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np

# ============================================================
# 模型加载（延迟导入避免启动慢）
# ============================================================
_BASE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("LAB_MODEL_DIR", str(_BASE / "models" / "skeleton_models")))
OUTPUT_DIR = Path(os.environ.get("LAB_OUTPUT_DIR", str(_BASE / "output")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

pose_landmarker = None
hand_landmarker = None
obj_model = None
obj_model_general = None  # 通用物体检测（日常用品）


def load_models():
    global pose_landmarker, hand_landmarker, obj_model, obj_model_general

    if pose_landmarker is not None:
        return  # 已加载

    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision.core.image import Image as MPImage, ImageFormat as MPImageFormat
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    from ultralytics import YOLO

    print("Loading models...")

    # Pose
    pose_opt = mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "pose_landmarker.task")),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_poses=3,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opt)

    # Hands
    hand_opt = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opt)

    # Object detection — 物理器材检测 v2 + 通用物体检测
    physics_model = Path(__file__).resolve().parent / "physics_detector_v3.pt"
    if not physics_model.exists():
        physics_model = Path(__file__).resolve().parent / "models" / "physics_detector_v3.pt"
    if physics_model.exists():
        obj_model = YOLO(str(physics_model))
        print("  Using physics_detector_v3.pt (11 classes: ruler/caliper/micrometer/balance/.../stopwatch/weight)")
    else:
        obj_model = YOLO('yolov8s.pt')
        print("  Using yolov8s.pt (generic)")
    # 同时加载通用模型检测日常用品
    general_model = Path(__file__).resolve().parent / "models" / "yolov8s.pt"
    obj_model_general = YOLO(str(general_model) if general_model.exists() else 'yolov8s.pt')
    print("  Using yolov8s.pt (80 daily objects: cup/bottle/phone/book/...)")

    print("  Pose + Hands + YOLO: OK")
    return True


# ============================================================
# 关键点定义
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


def point_to_bbox_dist(px, py, bbox):
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return np.sqrt(dx**2 + dy**2)


# ============================================================
# 单帧提取
# ============================================================
def extract_frame_light(frame_bgr, frame_idx, w, h):
    """轻量版：只跑 MediaPipe Pose+Hands（骨架），不跑 YOLO（物体），每帧可跑"""
    from mediapipe.tasks.python.vision.core.image import Image as MPImage, ImageFormat as MPImageFormat

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = MPImage(image_format=MPImageFormat.SRGB, data=frame_rgb)

    result = {"frame": frame_idx, "persons": [], "objects": [], "actions": []}

    # Pose
    pose_result = pose_landmarker.detect(mp_image)
    pose_list = pose_result.pose_landmarks

    # Hands
    hand_result = hand_landmarker.detect(mp_image)
    hand_list = hand_result.hand_landmarks
    handedness_list = hand_result.handedness

    all_wrist_positions = []
    person_centroids = []
    if pose_list:
        for plm in pose_list:
            person = {"pose": {}, "arm_keypoints": {}, "left_hand": None, "right_hand": None}
            for i, name in enumerate(POSE_NAMES):
                person["pose"][name] = lm_to_dict(plm[i], w, h)
            for name, idx in ARM_INDICES.items():
                person["arm_keypoints"][name] = lm_to_dict(plm[idx], w, h)
            xs = [plm[i].x * w for i in range(33) if plm[i].visibility > 0.5]
            ys = [plm[i].y * h for i in range(33) if plm[i].visibility > 0.5]
            if len(xs) > 5:
                person_centroids.append((sum(xs)/len(xs), sum(ys)/len(ys)))
            for idx in [15, 16]:
                if plm[idx].visibility > 0.5:
                    all_wrist_positions.append((plm[idx].x * w, plm[idx].y * h))
            result["persons"].append(person)

    if hand_list:
        for i, hand_lms in enumerate(hand_list):
            side = handedness_list[i][0].category_name
            wrist = hand_lms[0]
            all_wrist_positions.append((wrist.x * w, wrist.y * h))
            if result["persons"]:
                # Match to closest person
                hk = "left_hand" if side == "Left" else "right_hand"
                pw_name = f"{'left' if side == 'Left' else 'right'}_wrist"
                best_p, best_d = None, float("inf")
                for person in result["persons"]:
                    pw = person["arm_keypoints"].get(pw_name)
                    if pw and pw.get("visibility", 0) > 0.5:
                        d = (wrist.x * w - pw["px"])**2 + (wrist.y * h - pw["py"])**2
                        if d < best_d: best_d, best_p = d, person
                target = best_p if best_p else result["persons"][0]
                target[hk] = {name: lm_to_dict(hand_lms[j], w, h) for j, name in enumerate(HAND_NAMES)}

    if not result["persons"] and hand_list:
        person = {"pose": {}, "arm_keypoints": {}}
        for i, hand_lms in enumerate(hand_list):
            side = handedness_list[i][0].category_name
            hk = "left_hand" if side == "Left" else "right_hand"
            person[hk] = {name: lm_to_dict(hand_lms[j], w, h) for j, name in enumerate(HAND_NAMES)}
        result["persons"].append(person)

    return result


def extract_frame(frame_bgr, frame_idx, w, h, conf_thresh=0.35):
    from mediapipe.tasks.python.vision.core.image import Image as MPImage, ImageFormat as MPImageFormat

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = MPImage(image_format=MPImageFormat.SRGB, data=frame_rgb)
    diag = np.sqrt(w**2 + h**2)

    result = {"frame": frame_idx, "persons": [], "objects": [], "actions": []}

    # --- 先跑 Pose，获取人物区域用于背景剔除 ---
    # (复用下方已创建的 mp_image，避免重复 cvtColor)
    pose_result = pose_landmarker.detect(mp_image)
    pose_list = pose_result.pose_landmarks

    # 计算人物区域 (扩展20%)
    person_roi = None
    if pose_list:
        all_xs, all_ys = [], []
        for plm in pose_list:
            for lm in plm:
                if lm.visibility > 0.5:
                    all_xs.append(lm.x * w)
                    all_ys.append(lm.y * h)
        if all_xs:
            margin = 0.20
            rx1 = max(0, int(min(all_xs) - (max(all_xs)-min(all_xs))*margin))
            ry1 = max(0, int(min(all_ys) - (max(all_ys)-min(all_ys))*margin))
            rx2 = min(w, int(max(all_xs) + (max(all_xs)-min(all_xs))*margin))
            ry2 = min(h, int(max(all_ys) + (max(all_ys)-min(all_ys))*margin))
            if rx2 > rx1+50 and ry2 > ry1+50:
                person_roi = (rx1, ry1, rx2, ry2)

    # --- YOLO 物体检测（只在人物区域，剔除背景） ---
    if person_roi:
        rx1, ry1, rx2, ry2 = person_roi
        crop = frame_bgr[ry1:ry2, rx1:rx2]
        yolo_results = obj_model(crop, conf=conf_thresh, verbose=False)
    else:
        yolo_results = obj_model(frame_bgr, conf=conf_thresh, verbose=False)

    detected_objects = []
    for r in yolo_results:
        if r.boxes is None: continue
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # 映射回全图坐标
            if person_roi:
                x1 += rx1; x2 += rx1
                y1 += ry1; y2 += ry1
            name = obj_model.names.get(cls_id, str(cls_id))
            detected_objects.append({
                "class_name": name, "confidence": round(conf, 4),
                "bbox": {"x1": round(x1,1),"y1":round(y1,1),"x2":round(x2,1),"y2":round(y2,1)},
                "center": {"x": round((x1+x2)/2,1), "y": round((y1+y2)/2,1)},
                "area": round((x2-x1)*(y2-y1), 1),
                "source": "physics",
            })

    # --- YOLO 物体检测（日常用品，同样只在人物区域） ---
    DAILY_OBJECTS = {"cup", "bottle", "wine glass", "cell phone", "book",
                     "laptop", "mouse", "keyboard", "remote", "clock",
                     "scissors", "fork", "knife", "spoon", "bowl",
                     "backpack", "umbrella", "sports ball"}
    if person_roi:
        general_results = obj_model_general(crop, conf=0.25, verbose=False)
    else:
        general_results = obj_model_general(frame_bgr, conf=0.25, verbose=False)
    for r in general_results:
        if r.boxes is None: continue
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < 0.3: continue
            name = obj_model_general.names.get(cls_id, str(cls_id))
            if name == "person": continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            if person_roi:
                x1 += rx1; x2 += rx1
                y1 += ry1; y2 += ry1
            # 去重
            dup = False
            for dobj in detected_objects:
                ox1, oy1 = dobj["bbox"]["x1"], dobj["bbox"]["y1"]
                ox2, oy2 = dobj["bbox"]["x2"], dobj["bbox"]["y2"]
                ix1, ix2 = max(x1, ox1), min(x2, ox2)
                iy1, iy2 = max(y1, oy1), min(y2, oy2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2-ix1)*(iy2-iy1)
                    union = (x2-x1)*(y2-y1) + (ox2-ox1)*(oy2-oy1) - inter
                    if union > 0 and inter/union > 0.5:
                        dup = True; break
            if not dup:
                detected_objects.append({
                    "class_name": name, "confidence": round(conf, 4),
                    "bbox": {"x1": round(x1,1),"y1":round(y1,1),"x2":round(x2,1),"y2":round(y2,1)},
                    "center": {"x": round((x1+x2)/2,1), "y": round((y1+y2)/2,1)},
                    "area": round((x2-x1)*(y2-y1), 1),
                    "source": "daily",
                })

    # 过滤掉 person
    result["objects"] = [o for o in detected_objects if o["class_name"] != "person"]

    # --- Pose（复用背景剔除时已检测的结果） ---
    pose_landmarks_list = pose_list  # 已在上方检测过

    # --- 用 Pose 关键点构建人体区域 + 手腕位置 + 人物重心 ---
    person_bboxes = []
    all_wrist_positions = []  # 用于过滤背景误检
    person_centroids = []     # 人物重心
    if pose_landmarks_list:
        for plm in pose_landmarks_list:
            xs = [lm.x * w for lm in plm if lm.visibility > 0.5]
            ys = [lm.y * h for lm in plm if lm.visibility > 0.5]
            if len(xs) > 5:
                person_bboxes.append((min(xs), min(ys), max(xs), max(ys)))
                person_centroids.append((sum(xs)/len(xs), sum(ys)/len(ys)))
            # 记录手腕位置
            for idx in [15, 16]:
                if plm[idx].visibility > 0.5:
                    all_wrist_positions.append((plm[idx].x * w, plm[idx].y * h))

    filtered_objects = []
    for obj in result["objects"]:
        b = obj["bbox"]
        ox1, oy1, ox2, oy2 = b["x1"], b["y1"], b["x2"], b["y2"]
        obj_area = (ox2 - ox1) * (oy2 - oy1)
        if obj_area <= 0:
            continue
        # 规则1: 检查与人体区域重叠 > 50% → 剔除
        skip = False
        for px1, py1, px2, py2 in person_bboxes:
            ix1, iy1 = max(ox1, px1), max(oy1, py1)
            ix2, iy2 = min(ox2, px2), min(oy2, py2)
            if ix2 > ix1 and iy2 > iy1:
                if (ix2 - ix1) * (iy2 - iy1) / obj_area > 0.5:
                    skip = True
                    break
        if skip:
            continue
        # 规则2: 物体必须靠近人的手腕或人体重心（否则视为背景噪声）
        obj_cx = (ox1 + ox2) / 2
        obj_cy = (oy1 + oy2) / 2
        near_person = False
        # 检查手腕距离
        for wx, wy in all_wrist_positions:
            if np.sqrt((obj_cx - wx) ** 2 + (obj_cy - wy) ** 2) < diag * 0.35:
                near_person = True; break
        # 检查人体重心距离
        if not near_person:
            for cx, cy in person_centroids:
                if np.sqrt((obj_cx - cx) ** 2 + (obj_cy - cy) ** 2) < diag * 0.5:
                    near_person = True; break
        # 没有人时 → 极高置信度才保留（>=0.95），减少背景噪点
        if not all_wrist_positions and not person_centroids:
            if obj["confidence"] >= 0.95:
                filtered_objects.append(obj)
            continue
        # 有人 → 人附近的物体保留，远离人的需高置信度
        if near_person:
            filtered_objects.append(obj)
        elif obj["confidence"] >= 0.90:
            filtered_objects.append(obj)
    result["objects"] = filtered_objects

    # --- Hands ---
    hand_result = hand_landmarker.detect(mp_image)
    hand_lms_list = hand_result.hand_landmarks
    handedness_list = hand_result.handedness

    detected_hands = []
    if hand_lms_list:
        for i, hand_lms in enumerate(hand_lms_list):
            side = handedness_list[i][0].category_name
            detected_hands.append((side, hand_lms))
            # 把手部手腕位置加入过滤列表
            wrist = hand_lms[0]
            all_wrist_positions.append((wrist.x * w, wrist.y * h))

    # --- 构造人物 ---
    if pose_landmarks_list:
        for p_idx, pose_lms in enumerate(pose_landmarks_list):
            person = {"person_id": p_idx, "pose": {}, "arm_keypoints": {},
                      "left_hand": None, "right_hand": None, "interactions": []}
            for i, name in enumerate(POSE_NAMES):
                person["pose"][name] = lm_to_dict(pose_lms[i], w, h)
            for name, idx in ARM_INDICES.items():
                person["arm_keypoints"][name] = lm_to_dict(pose_lms[idx], w, h)
            result["persons"].append(person)

        # 手-人匹配
        for hand_side, hand_lms in detected_hands:
            pose_wrist_name = f"{'left' if hand_side == 'Left' else 'right'}_wrist"
            hand_wrist = hand_lms[0]
            best_person, best_dist = None, float("inf")
            for person in result["persons"]:
                pw = person["arm_keypoints"].get(pose_wrist_name)
                if pw and pw.get("visibility", 0) > 0.5:
                    dist = (hand_wrist.x * w - pw["px"])**2 + (hand_wrist.y * h - pw["py"])**2
                    if dist < best_dist:
                        best_dist, best_person = dist, person
            max_d = (diag * 0.3) ** 2
            target = best_person if (best_person and best_dist < max_d) else (result["persons"][0] if result["persons"] else None)
            if target is None:
                target = {"person_id": 99, "pose": {}, "arm_keypoints": {},
                          "left_hand": None, "right_hand": None, "interactions": []}
                result["persons"].append(target)
            hk = "left_hand" if hand_side == "Left" else "right_hand"
            target[hk] = {}
            for j, name in enumerate(HAND_NAMES):
                target[hk][name] = lm_to_dict(hand_lms[j], w, h)

    elif detected_hands:
        person = {"person_id": 0, "pose": {}, "arm_keypoints": {},
                  "left_hand": None, "right_hand": None, "interactions": []}
        for hand_side, hand_lms in detected_hands:
            hk = "left_hand" if hand_side == "Left" else "right_hand"
            person[hk] = {}
            for j, name in enumerate(HAND_NAMES):
                person[hk][name] = lm_to_dict(hand_lms[j], w, h)
        result["persons"].append(person)

    # --- 手-物交互 ---
    for person in result["persons"]:
        for hand_side, hk in [("left", "left_hand"), ("right", "right_hand")]:
            hand = person.get(hk)
            if not hand:
                continue
            hand_pts = [hand.get(k) for k in ["wrist", "index_finger_tip",
                         "middle_finger_tip", "thumb_tip"] if hand.get(k)]
            for obj in result["objects"]:
                bbox = (obj["bbox"]["x1"], obj["bbox"]["y1"],
                        obj["bbox"]["x2"], obj["bbox"]["y2"])
                touching = sum(1 for hp in hand_pts
                               if point_to_bbox_dist(hp["px"], hp["py"], bbox) < diag * 0.08)
                if touching >= 2:
                    person["interactions"].append({
                        "type": "holding", "hand": hand_side,
                        "object_class": obj["class_name"],
                        "object_name": obj["class_name"],
                        "object_bbox": obj["bbox"],
                        "touching_keypoints": touching,
                    })

        # 动作识别
        for inter in person.get("interactions", []):
            pose = person.get("pose", {})
            hk = f"{inter['hand']}_hand"
            hand = person.get(hk, {})
            wrist = hand.get("wrist", {})
            wx, wy = wrist.get("px", 0), wrist.get("py", 0)
            obj_name = inter["object_name"]

            # 喝水：手拿水杯/瓶子 + 靠近嘴
            if obj_name in ["cup", "bottle", "wine_glass"]:
                for mp_name in ["nose", "mouth_left", "mouth_right"]:
                    mp = pose.get(mp_name, {})
                    mx, my = mp.get("px", 0), mp.get("py", 0)
                    if mx > 0 and np.sqrt((wx - mx)**2 + (wy - my)**2) < diag * 0.10:
                        result["actions"].append({
                            "type": "drinking", "hand": inter["hand"],
                            "object": obj_name,
                            "confidence": "high" if np.sqrt((wx - mx)**2 + (wy - my)**2) < diag * 0.06 else "medium",
                        })
                        break

            # 打电话
            if obj_name == "cell_phone":
                for ear_name in ["left_ear", "right_ear"]:
                    ear = pose.get(ear_name, {})
                    ex, ey = ear.get("px", 0), ear.get("py", 0)
                    if ex > 0 and np.sqrt((wx - ex)**2 + (wy - ey)**2) < diag * 0.12:
                        result["actions"].append({
                            "type": "on_phone", "hand": inter["hand"],
                            "object": obj_name,
                        })
                        break

            # 通用持物 / 使用工具
            # 物理器材关键词
            physics_tools = ["scissors", "fork", "knife", "spoon", "mouse",
                           "keyboard", "remote", "cell phone", "book",
                           "laptop", "clock", "toothbrush", "screwdriver"]
            is_tool = any(t in obj_name for t in physics_tools)

            result["actions"].append({
                "type": "using_tool" if is_tool else "holding_object",
                "hand": inter["hand"],
                "object": obj_name,
            })

    # 去重 actions
    seen = set()
    unique_actions = []
    for a in result["actions"]:
        key = (a["type"], a.get("hand", ""), a.get("object", ""))
        if key not in seen:
            seen.add(key)
            unique_actions.append(a)
    result["actions"] = unique_actions

    return result


# ============================================================
# 可视化
# ============================================================
def draw_all(image, frame_data, show_fps=0):
    h, w = image.shape[:2]

    # --- FPS ---
    if show_fps > 0:
        cv2.putText(image, f"FPS: {show_fps:.1f}", (w - 130, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # --- 物体检测框 ---
    for obj in frame_data.get("objects", []):
        b = obj["bbox"]
        x1, y1, x2, y2 = int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"])
        label = f"{obj['class_name']} {obj['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 100, 100), 2)
        cv2.putText(image, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)

    # --- 动作标签 ---
    y_offset = 30
    action_colors = {
        "drinking": (0, 255, 255),
        "on_phone": (255, 200, 0),
        "holding_object": (0, 255, 128),
        "using_tool": (255, 128, 0),
    }
    action_labels = {
        "drinking": "DRINKING",
        "on_phone": "ON PHONE",
        "holding_object": "HOLDING",
        "using_tool": "USING TOOL",
    }
    for action in frame_data.get("actions", []):
        atype = action["type"]
        label = f"[{action_labels.get(atype, atype)}] {action.get('object', '')} ({action.get('hand', '')})"
        color = action_colors.get(atype, (255, 255, 255))
        cv2.putText(image, label, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        y_offset += 28

    # --- 身体骨架 ---
    for person in frame_data.get("persons", []):
        pose = person.get("pose", {})

        # 手臂连线 (黄色粗线，重点)
        arm_conns = [
            ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
            ("left_shoulder", "right_shoulder"),
            # 手部延伸：腕→手指
            ("left_wrist", "left_pinky"), ("left_wrist", "left_index"), ("left_wrist", "left_thumb"),
            ("right_wrist", "right_pinky"), ("right_wrist", "right_index"), ("right_wrist", "right_thumb"),
        ]
        for a, b in arm_conns:
            pa, pb = pose.get(a), pose.get(b)
            if pa and pb and pa.get("visibility", 0) > 0.5 and pb.get("visibility", 0) > 0.5:
                cv2.line(image, (int(pa["px"]), int(pa["py"])),
                         (int(pb["px"]), int(pb["py"])), (0, 255, 255), 3)
        # 手臂关键点(大黄圆)
        for name in ARM_INDICES:
            pt = pose.get(name)
            if pt and pt.get("visibility", 0) > 0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 6, (0, 255, 255), -1)

        # 躯干连线 (白色粗线，明显)
        torso_conns = [
            ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"),
        ]
        for a, b in torso_conns:
            pa, pb = pose.get(a), pose.get(b)
            if pa and pb and pa.get("visibility", 0) > 0.5 and pb.get("visibility", 0) > 0.5:
                cv2.line(image, (int(pa["px"]), int(pa["py"])),
                         (int(pb["px"]), int(pb["py"])), (255, 255, 255), 3)
        # 躯干关键点
        for name in ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]:
            pt = pose.get(name)
            if pt and pt.get("visibility", 0) > 0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 5, (255, 255, 255), -1)

        # 腿部连线 (青色中等线)
        leg_conns = [
            ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
            ("left_ankle", "left_heel"), ("left_heel", "left_foot_index"),
            ("right_ankle", "right_heel"), ("right_heel", "right_foot_index"),
        ]
        for a, b in leg_conns:
            pa, pb = pose.get(a), pose.get(b)
            if pa and pb and pa.get("visibility", 0) > 0.5 and pb.get("visibility", 0) > 0.5:
                cv2.line(image, (int(pa["px"]), int(pa["py"])),
                         (int(pb["px"]), int(pb["py"])), (255, 200, 100), 2)

        # 腿部关键点
        for name in ["left_hip", "right_hip", "left_knee", "right_knee",
                     "left_ankle", "right_ankle", "left_heel", "right_heel"]:
            pt = pose.get(name)
            if pt and pt.get("visibility", 0) > 0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 4, (255, 200, 100), -1)

        # 面部连线 (浅色细线)
        face_conns = [
            ("nose", "left_eye_inner"), ("nose", "right_eye_inner"),
            ("left_eye_inner", "left_eye"), ("left_eye", "left_eye_outer"),
            ("right_eye_inner", "right_eye"), ("right_eye", "right_eye_outer"),
            ("left_eye", "left_ear"), ("right_eye", "right_ear"),
            ("mouth_left", "mouth_right"),
        ]
        for a, b in face_conns:
            pa, pb = pose.get(a), pose.get(b)
            if pa and pb and pa.get("visibility", 0) > 0.5 and pb.get("visibility", 0) > 0.5:
                cv2.line(image, (int(pa["px"]), int(pa["py"])),
                         (int(pb["px"]), int(pb["py"])), (180, 180, 200), 1)
        # 面部关键点
        for name in ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]:
            pt = pose.get(name)
            if pt and pt.get("visibility", 0) > 0.5:
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 3, (180, 180, 200), -1)

        hand_conns = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        for side, hk in [("left", "left_hand"), ("right", "right_hand")]:
            hand = person.get(hk)
            if not hand:
                continue
            color = (0, 255, 0) if side == "left" else (0, 200, 255)
            for a, b in hand_conns:
                pa, pb = hand.get(HAND_NAMES[a]), hand.get(HAND_NAMES[b])
                if pa and pb:
                    cv2.line(image, (int(pa["px"]), int(pa["py"])),
                             (int(pb["px"]), int(pb["py"])), color, 2)
            for name, pt in hand.items():
                cv2.circle(image, (int(pt["px"]), int(pt["py"])), 3, color, -1)

            for inter in person.get("interactions", []):
                if inter["hand"] == side:
                    wrist = hand.get("wrist")
                    if wrist:
                        cv2.circle(image, (int(wrist["px"]), int(wrist["py"])), 18, (0, 0, 255), 3)
                        cv2.putText(image, f"HOLD:{inter['object_name']}",
                                    (int(wrist["px"]) + 22, int(wrist["py"]) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)

        for action in frame_data.get("actions", []):
            if action["type"] == "drinking":
                nose = pose.get("nose")
                if nose:
                    cv2.circle(image, (int(nose["px"]), int(nose["py"])), 25, (0, 255, 255), 3)
            elif action["type"] == "on_phone":
                for ear_name in ["left_ear", "right_ear"]:
                    ear = pose.get(ear_name)
                    if ear and ear.get("visibility", 0) > 0.5:
                        cv2.circle(image, (int(ear["px"]), int(ear["py"])), 25, (255, 200, 0), 3)

    return image


# ============================================================
# 视频文件模式
# ============================================================
def process_video(video_path, step_frames=1, save_viz=True, save_json=True, show_live=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    process_frames = total_frames // step_frames

    print(f"\nVideo: {w}x{h}, {fps:.1f}fps, {total_frames} frames")
    print(f"Mode: {'save+live' if show_live else 'save only'}")

    video_name = Path(video_path).stem

    viz_writer = None
    if save_viz:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        viz_out = OUTPUT_DIR / f"skeleton_viz_with_objects_{video_name}.mp4"
        viz_writer = cv2.VideoWriter(str(viz_out), fourcc, fps / step_frames, (w, h))

    all_frames = []
    frame_idx = 0
    processed = 0
    t0 = time.time()
    fps_smooth = deque(maxlen=30)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step_frames != 0:
            frame_idx += 1
            continue

        t_frame = time.time()
        frame_data = extract_frame(frame, frame_idx, w, h)
        fps_smooth.append(1.0 / max(time.time() - t_frame, 0.001))
        cur_fps = np.mean(fps_smooth)
        all_frames.append(frame_data)

        vis = draw_all(frame.copy(), frame_data, show_fps=cur_fps)

        if show_live:
            cv2.imshow("Skeleton + Objects (Video)", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[User stopped]")
                break

        if viz_writer:
            viz_writer.write(vis)

        processed += 1
        if processed % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / processed * (process_frames - processed)
            recent = all_frames[-50:]
            n_pose = sum(1 for f in recent if f["persons"] and f["persons"][0].get("pose"))
            n_hands = sum(1 for f in recent if f["persons"] and
                          (f["persons"][0].get("left_hand") or f["persons"][0].get("right_hand")))
            n_objs = sum(len(f["objects"]) for f in recent)
            n_acts = sum(len(f["actions"]) for f in recent)
            print(f"  [{processed:5d}/{process_frames}] "
                  f"pose:{n_pose}/50 hand:{n_hands}/50 "
                  f"obj:{n_objs:3d} act:{n_acts:2d} | "
                  f"{cur_fps:.1f}fps ETA:{eta:.0f}s")

        frame_idx += 1

    cap.release()
    if viz_writer:
        viz_writer.release()
    if show_live:
        cv2.destroyAllWindows()

    elapsed = time.time() - t0
    print(f"\nDone: {elapsed:.1f}s ({process_frames/elapsed:.1f} FPS avg)")

    # Statistics
    n_pose = sum(1 for f in all_frames if f["persons"] and f["persons"][0].get("pose"))
    n_hands = sum(1 for f in all_frames if f["persons"] and
                  (f["persons"][0].get("left_hand") or f["persons"][0].get("right_hand")))
    n_objs = sum(1 for f in all_frames if f["objects"])
    n_acts = sum(1 for f in all_frames if f["actions"])
    print(f"Frames: pose={n_pose}({n_pose/process_frames*100:.1f}%) "
          f"hands={n_hands}({n_hands/process_frames*100:.1f}%) "
          f"objects={n_objs}({n_objs/process_frames*100:.1f}%) "
          f"actions={n_acts}({n_acts/process_frames*100:.1f}%)")

    # Save JSON
    if save_json:
        json_out = OUTPUT_DIR / f"skeleton_data_with_objects_{video_name}.json"
        output = {
            "video": {"path": video_path, "width": w, "height": h,
                       "fps": fps, "total_frames": total_frames},
            "processing": {"step_frames": step_frames, "processed_frames": process_frames},
            "landmark_names": {"pose": POSE_NAMES, "hand": HAND_NAMES},
            "frames": all_frames,
        }
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False)
        print(f"JSON: {json_out} ({json_out.stat().st_size/1024/1024:.1f} MB)")


# ============================================================
# 摄像头实时模式
# ============================================================
def process_webcam(cam_id=0, save_video=True, flip_horizontal=True):
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"ERROR: Cannot open camera {cam_id}")
        return

    # 尝试设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\nCamera {cam_id}: {w}x{h}")
    print("Keys: [q] quit  [s] save snapshot  [r] start/stop recording  [f] flip camera")
    print("      [+/-] adjust confidence  [1/2/3] YOLO model size")
    print()

    # 录制
    recorder = None
    recording = False
    record_path = None

    # FPS
    fps_smooth = deque(maxlen=30)
    frame_count = 0
    last_result = {"frame": 0, "persons": [], "objects": [], "actions": []}

    # 可调参数
    conf_thresh = 0.75
    flip = flip_horizontal

    cv2.namedWindow("Skeleton + Objects (Live)", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera disconnected")
            break

        if flip:
            frame = cv2.flip(frame, 1)

        t0 = time.time()
        frame_count += 1

        # 骨架每帧都跑，物体跳5帧跑，但物体框一直保持显示
        if frame_count % 5 == 0:
            last_result = extract_frame(frame, frame_count, w, h, conf_thresh)
        else:
            light = extract_frame_light(frame, frame_count, w, h)
            light["objects"] = last_result.get("objects", [])
            light["actions"] = last_result.get("actions", [])
            # 把手部交互也带上
            for i, p in enumerate(light.get("persons", [])):
                if i < len(last_result.get("persons", [])):
                    p["interactions"] = last_result["persons"][i].get("interactions", [])
            last_result = light

        fps_smooth.append(1.0 / max(time.time() - t0, 0.001))
        cur_fps = np.mean(fps_smooth)

        vis = draw_all(frame.copy(), last_result, show_fps=cur_fps)

        # 状态栏
        status_color = (0, 255, 0)
        status = f"LIVE | conf={conf_thresh:.2f} | Frame:{frame_count}"
        if recording:
            status_color = (0, 0, 255)
            status = f"REC {status}"
        cv2.putText(vis, status, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

        cv2.imshow("Skeleton + Objects (Live)", vis)

        if recorder and recording:
            recorder.write(vis)

        key = cv2.waitKey(1) & 0xFF

        # --- 键盘控制 ---
        if key == ord('q'):
            print("\nQuit (q)")
            break
        elif key == ord('f'):
            flip = not flip
            print(f"Flip: {flip}")
        elif key == ord('s'):
            snap_path = OUTPUT_DIR / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(snap_path), vis)
            print(f"Snapshot saved: {snap_path}")
        elif key == ord('r'):
            if recording:
                recording = False
                if recorder:
                    recorder.release()
                    recorder = None
                print(f"Recording stopped: {record_path}")
            else:
                ts = time.strftime('%Y%m%d_%H%M%S')
                record_path = OUTPUT_DIR / f"webcam_recording_{ts}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                recorder = cv2.VideoWriter(str(record_path), fourcc, 15, (w, h))
                recording = True
                print(f"Recording started: {record_path}")
        elif key == ord('+') or key == ord('='):
            conf_thresh = min(0.9, conf_thresh + 0.05)
            print(f"Confidence threshold: {conf_thresh:.2f}")
        elif key == ord('-'):
            conf_thresh = max(0.1, conf_thresh - 0.05)
            print(f"Confidence threshold: {conf_thresh:.2f}")

    cap.release()
    if recorder:
        recorder.release()
    cv2.destroyAllWindows()

    if record_path and Path(record_path).exists():
        print(f"\nRecording saved: {record_path}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Skeleton + Object + Action Detector")
    parser.add_argument("--video", "-v", type=str, default=None,
                        help="Path to video file (omit for webcam mode)")
    parser.add_argument("--cam", "-c", type=int, default=0,
                        help="Camera ID (default: 0)")
    parser.add_argument("--step", type=int, default=1,
                        help="Process every N frames (video mode only, default: 1)")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save output files")
    parser.add_argument("--show", action="store_true",
                        help="Show live preview in video mode")
    parser.add_argument("--no-flip", action="store_true",
                        help="Don't flip webcam horizontally")
    args = parser.parse_args()

    print("=" * 60)
    print("Skeleton + Object + Action Detector")
    print("=" * 60)

    load_models()

    if args.video:
        process_video(
            args.video,
            step_frames=args.step,
            save_viz=not args.no_save,
            save_json=not args.no_save,
            show_live=args.show,
        )
    else:
        print("\nStarting webcam mode...")
        print("Make sure your camera is connected.\n")
        process_webcam(
            cam_id=args.cam,
            save_video=not args.no_save,
            flip_horizontal=not args.no_flip,
        )


if __name__ == "__main__":
    main()
