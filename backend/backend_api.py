"""
物理实验骨架检测后端 API —— 对接前端模型管线

启动: python backend_api.py
端口: 5001
前端通过 http://localhost:5001/api/models/frame-perception 调用
"""

import json
import time
import io
import base64
import traceback
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import threading
import uuid

# ============================================================
# 异步任务系统
# ============================================================
from analysis_tasks import AnalysisTaskStore

task_store = AnalysisTaskStore(Path(__file__).resolve().parent / "output" / "analysis-tasks.sqlite3")
task_store.interrupt_incomplete()

app = Flask(__name__)
CORS(app)

from experiment_api import create_experiment_blueprint, run_protocol_analysis
app.register_blueprint(create_experiment_blueprint(
    task_store, Path(__file__).resolve().parents[1] / "frontend" / "public" / "uploads",
    runner=lambda task_id, video, protocol: run_protocol_analysis(
        task_store, task_id, video, protocol, auxiliary_analyzer=run_emotion_safety_analysis)))

# ============================================================
# 模型加载
# ============================================================
MODEL_DIR = Path(r"E:\skeleton_models")
PROJECT_DIR = Path(r"E:\课题组（具身智能）\物理实验骨架")
# 便携模式：绝对路径不存在时回退到本文件所在目录（打包分发用）
_BASE = Path(__file__).resolve().parent
if not MODEL_DIR.exists():
    MODEL_DIR = _BASE / "models" / "skeleton_models"
if not PROJECT_DIR.exists():
    PROJECT_DIR = _BASE
# 器材模型：原工作站放在项目目录，便携包放在 backend/models/
WEIGHTS_DIR = PROJECT_DIR if (PROJECT_DIR / "lab_detector_v5.pt").exists() else _BASE / "models"

print("Loading models...")

# MediaPipe Pose + Hands
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image as MPImage, ImageFormat as MPImageFormat
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

pose_opt = mp_vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "pose_landmarker.task")),
    running_mode=VisionTaskRunningMode.IMAGE, num_poses=3,
    min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
pose_lm = mp_vision.PoseLandmarker.create_from_options(pose_opt)

hand_opt = mp_vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
    running_mode=VisionTaskRunningMode.IMAGE, num_hands=2,
    min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
hand_lm = mp_vision.HandLandmarker.create_from_options(hand_opt)

# 器材检测模型：23类主模型（展示）+ 物理专用模型（打分专用，物理器材精度更高）
from ultralytics import YOLO
# 主模型优先用微调后的 v5（透明化学器材大幅提升），无 v5 时回退 v4
lab_model = WEIGHTS_DIR / "lab_detector_v5.pt"
if not lab_model.exists():
    lab_model = WEIGHTS_DIR / "lab_detector_v4.pt"
physics_model = WEIGHTS_DIR / "physics_detector_v3.pt"
obj_model = None
physics_obj_model = None
if physics_model.exists():
    physics_obj_model = YOLO(str(physics_model))
    print("  Physics detector v3 loaded (12 classes, scoring dedicated)")
if lab_model.exists():
    obj_model = YOLO(str(lab_model))
    print(f"  Lab detector loaded (23 classes: physics+chemistry+biology): {lab_model.name}")
if obj_model is None and physics_obj_model is not None:
    obj_model = physics_obj_model
if obj_model is None:
    obj_model = YOLO(str(WEIGHTS_DIR / "yolov8s.pt"))
    print(f"  Using generic YOLO (no lab model found)")

# 化学器材补充模型（烧杯 beaker + 滴定管 burette，与主模型并行）
chem_model = None
chem_model_path = WEIGHTS_DIR / "chem_detector.pt"
if chem_model_path.exists():
    chem_model = YOLO(str(chem_model_path))
    print("  Chem detector loaded (beaker + burette)")

# 化学+生物器材补充模型（10类：漏斗类/容量瓶/蒸发皿/研钵/载玻片/解剖剪等）
chem_bio_model = None
chem_bio_path = WEIGHTS_DIR / "chem_bio_detector.pt"
if chem_bio_path.exists():
    chem_bio_model = YOLO(str(chem_bio_path))
    print("  Chem+Bio detector loaded (10 classes)")

# General YOLO for daily objects
obj_general = YOLO(str(WEIGHTS_DIR / "yolov8s.pt"))

print("All models loaded!")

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
HAND_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]


def process_frame(frame_bgr, frame_idx, fps):
    """处理单帧，返回检测结果"""
    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = MPImage(image_format=MPImageFormat.SRGB, data=frame_rgb)

    result = {
        "frameId": f"frame_{frame_idx:06d}",
        "timestampMs": int(frame_idx / fps * 1000) if fps else 0,
        "actions": [],
        "objects": [],
        "pose": None,
        "hands": [],
    }

    # Pose
    try:
        pr = pose_lm.detect(mp_image)
        if pr.pose_landmarks:
            for plm in pr.pose_landmarks:
                pose_data = {}
                for i, name in enumerate(POSE_NAMES):
                    lm = plm[i]
                    if lm.visibility > 0.5:
                        pose_data[name] = {"x": round(lm.x, 3), "y": round(lm.y, 3), "vis": round(lm.visibility, 3)}
                if pose_data:
                    result["pose"] = pose_data
                    break
    except:
        pass

    # Hands
    try:
        hr = hand_lm.detect(mp_image)
        if hr.hand_landmarks:
            for i, hlm in enumerate(hr.hand_landmarks):
                side = hr.handedness[i][0].category_name
                hand_data = {"side": side, "landmarks": {}}
                for j, name in enumerate(HAND_NAMES):
                    lm = hlm[j]
                    hand_data["landmarks"][name] = {"x": round(lm.x, 3), "y": round(lm.y, 3)}
                result["hands"].append(hand_data)
    except:
        pass

    # Objects (physics detector)
    try:
        yr = obj_model(frame_bgr, conf=0.5, verbose=False)
        for r in yr:
            if r.boxes is None: continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                name = obj_model.names.get(cls_id, str(cls_id))
                result["objects"].append({
                    "class": name, "confidence": round(conf, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "source": "physics",
                })
    except:
        pass

    # Objects (chem detector: beaker + burette)
    if chem_model is not None:
        try:
            yr = chem_model(frame_bgr, conf=0.4, verbose=False)
            for r in yr:
                if r.boxes is None: continue
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    name = chem_model.names.get(cls_id, str(cls_id))
                    result["objects"].append({
                        "class": name, "confidence": round(conf, 3),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "source": "chem",
                    })
        except:
            pass

    # Objects (chem+bio detector: 10 classes)
    if chem_bio_model is not None:
        try:
            yr = chem_bio_model(frame_bgr, conf=0.4, verbose=False)
            for r in yr:
                if r.boxes is None: continue
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    name = chem_bio_model.names.get(cls_id, str(cls_id))
                    result["objects"].append({
                        "class": name, "confidence": round(conf, 3),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "source": "chem_bio",
                    })
        except:
            pass

    # Objects (daily)
    try:
        yr2 = obj_general(frame_bgr, conf=0.3, verbose=False)
        DAILY = {"cup", "bottle", "wine glass", "cell phone", "book", "scissors"}
        for r in yr2:
            if r.boxes is None: continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = obj_general.names.get(cls_id, str(cls_id))
                if name == "person" or name not in DAILY: continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                result["objects"].append({
                    "class": name, "confidence": round(conf, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "source": "daily",
                })
    except:
        pass

    # Hand-object interaction detection
    if result["hands"] and result["objects"]:
        for hand in result["hands"]:
            wrist = hand["landmarks"].get("wrist", {})
            if not wrist: continue
            wx, wy = wrist["x"] * w, wrist["y"] * h
            for obj in result["objects"]:
                x1, y1, x2, y2 = obj["bbox"]
                obj_cx, obj_cy = (x1 + x2) / 2, (y1 + y2) / 2
                dist = ((wx - obj_cx) ** 2 + (wy - obj_cy) ** 2) ** 0.5
                if dist < (w * h) ** 0.5 * 0.25:
                    result["actions"].append({
                        "actionType": f"holding_{obj['class']}",
                        "confidence": obj["confidence"],
                        "hand": hand["side"],
                    })

    return result


# ============================================================
# API 路由
# ============================================================

# ============================================================
# 异步任务 API
# ============================================================

@app.route('/api/analyze/async', methods=['POST'])
def analyze_async():
    """提交视频异步分析，立即返回 taskId"""
    video_path = None
    if request.is_json:
        video_path = request.get_json().get("videoPath")
    elif 'video' in request.files:
        video_file = request.files['video']
        tmp_path = PROJECT_DIR / "output" / f"upload_{uuid.uuid4().hex[:8]}.mp4"
        video_file.save(str(tmp_path))
        video_path = str(tmp_path)

    if not video_path or not Path(video_path).exists():
        return jsonify({"error": "Video not found"}), 400

    step = max(1, int(request.args.get("step", 5)))
    task_id = uuid.uuid4().hex[:12]

    task_store.create(task_id, message='任务已提交，等待处理...', video_path=video_path)

    # 启动后台线程处理
    thread = threading.Thread(target=_run_analysis_task, args=(task_id, video_path, step), daemon=True)
    thread.start()

    return jsonify({"taskId": task_id, "status": "pending"})


@app.route('/api/analyze/async/<task_id>', methods=['GET'])
def analyze_task_status(task_id):
    """查询异步任务状态 / 结果"""
    task = task_store.get(task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404
    return jsonify({
        "taskId": task_id,
        "status": task["status"],
        "progress": task["progress"],
        "message": task.get("message", ""),
        "result": task.get("result"),
    })


def _run_analysis_task(task_id, video_path, step):
    """后台线程：逐帧检测视频"""
    try:
        task_store.update(task_id,
            status='processing',
            message='模型已加载，开始检测...',
        )

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_to_process = total_frames // step

        action_frames = []
        frame_idx = processed = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            processed += 1
            progress = int(processed / total_to_process * 95)
            ts_ms = int(frame_idx / fps * 1000)
            frame_result = process_frame(frame, frame_idx, fps)

            for action in frame_result.get("actions", []):
                action_frames.append({
                    "frameId": frame_result["frameId"],
                    "timestampMs": ts_ms,
                    "actionType": action["actionType"],
                    "confidence": action["confidence"],
                    "hand": action.get("hand"),
                    "objects": [o["class"] for o in frame_result.get("objects", [])],
                })

            # 每 30 帧更新一次进度
            if processed % 30 == 0:
                task_store.update(task_id,
                    progress=progress,
                    message=f'已检测 {processed}/{total_to_process} 帧，发现 {len(action_frames)} 个动作',
                )

            frame_idx += 1

        cap.release()

        # 聚合时间段内重复动作
        merged_actions = _merge_actions(action_frames, fps)

        result = {
            "totalFrames": total_frames,
            "processedFrames": processed,
            "actionCount": len(merged_actions),
            "actions": merged_actions,
            "videoFps": fps,
            "step": step,
        }

        task_store.update(task_id,
            status='completed',
            progress=100,
            message=f'检测完成！{processed} 帧，发现 {len(merged_actions)} 个动作',
            result=result,
        )

    except Exception as e:
        traceback.print_exc()
        task_store.update(task_id,
            status='error',
            message=str(e),
        )


def _merge_actions(action_frames, fps, gap_threshold=2.0):
    """合并相邻帧的重复动作，返回时间段"""
    if not action_frames:
        return []

    merged = []
    current = dict(action_frames[0])
    current["startMs"] = current["timestampMs"]
    current["endMs"] = current["timestampMs"]

    for af in action_frames[1:]:
        time_gap = (af["timestampMs"] - current["endMs"]) / 1000.0
        same_action = af["actionType"] == current["actionType"]
        if same_action and time_gap < gap_threshold:
            current["endMs"] = af["timestampMs"]
            current["confidence"] = max(current["confidence"], af["confidence"])
        else:
            merged.append(current)
            current = dict(af)
            current["startMs"] = current["timestampMs"]
            current["endMs"] = current["timestampMs"]
    merged.append(current)

    # 清理不需要的字段
    for m in merged:
        m.pop("timestampMs", None)
    return merged


# ============================================================
# 语义关键帧 API
# ============================================================

@app.route('/api/analyze/semantic-keyframes', methods=['POST'])
def semantic_keyframes():
    """提交语义关键帧分析（异步），返回 taskId
    body: {
      videoPath,
      keySteps: ["步骤1", "步骤2", ...],   # 前端实验的步骤描述（优先，自动映射动作类型）
      customSteps: [{name, actionType}],    # 用户自定义实验（结构化）
      experiment: spring|parallelogram|custom
    }
    逻辑：keySteps/customSteps 存在 → 通用分析器按步骤打分；
          否则 → 内置状态机（spring/parallelogram）
    """
    video_path = None
    custom_steps = None
    key_steps = None
    analysis_config = None
    if request.is_json:
        data = request.get_json()
        video_path = data.get("videoPath")
        experiment = data.get("experiment", "spring")
        custom_steps = data.get("customSteps")
        key_steps = data.get("keySteps")
        analysis_config = data.get("analysisConfig")

    if not video_path or not Path(video_path).exists():
        return jsonify({"error": "Video not found"}), 400

    # 关键步骤优先：把 keySteps 自动映射成动作类型后走通用分析器
    if key_steps:
        custom_steps = key_steps_to_custom_steps(key_steps)
        experiment = "custom"
    if experiment == "custom":
        if not custom_steps or len(custom_steps) < 2:
            return jsonify({"error": "至少需要2个步骤"}), 400

    task_id = uuid.uuid4().hex[:12]
    task_store.create(task_id, message='语义关键帧检测已提交')

    if experiment == "custom":
        thread = threading.Thread(target=_run_generic_analysis,
                                  args=(task_id, video_path, custom_steps, analysis_config), daemon=True)
    else:
        thread = threading.Thread(target=_run_semantic_keyframes, args=(task_id, video_path, experiment), daemon=True)
    thread.start()
    return jsonify({"taskId": task_id, "status": "pending"})


# ============================================================
# 实验语义状态机定义
# ============================================================

SPRING_EXPERIMENT = {
    "name": "探究弹簧弹力与形变量的关系",
    "states": ["S0_INIT", "S1_ZEROING", "S2_EQUILIBRIUM", "S3_LOADING", "S4_STABLE"],
    "labels": {
        "S0_INIT": "实验准备", "S1_ZEROING": "安装与归零",
        "S2_EQUILIBRIUM": "初态稳定", "S3_LOADING": "加载扰动",
        "S4_STABLE": "稳态测量",
    },
    "transition": lambda state, moving, hands, objs, iter_n: (
        # spring state machine
        "S1_ZEROING" if state == "S0_INIT" else
        ("S2_EQUILIBRIUM" if not moving else state) if state == "S1_ZEROING" else
        ("S3_LOADING" if moving or hands else state) if state == "S2_EQUILIBRIUM" else
        ("S4_STABLE" if not moving and not hands else state) if state == "S3_LOADING" else
        ("S3_LOADING" if moving or hands else state)
    ),
}

PARALLELOGRAM_EXPERIMENT = {
    "name": "验证力的平行四边形定则",
    "states": ["S0_IDLE", "S1_FIXING", "S2_DUAL_PULL", "S3_MARKING", "S4_SOLO_PULL", "S5_SOLO_VERIFY"],
    "labels": {
        "S0_IDLE": "器材准备", "S1_FIXING": "固定器材",
        "S2_DUAL_PULL": "两力拉橡皮筋", "S3_MARKING": "描点记录",
        "S4_SOLO_PULL": "单力拉至同一点", "S5_SOLO_VERIFY": "验证节点重合",
    },
}


def _parallelogram_transition(state, moving, hands, dyna_count, pencil_seen):
    """力的平行四边形定则状态机（6阶段精细版）
    dyna_count: 画面中弹簧测力计数量 (0/1/2)
    pencil_seen: 是否检测到铅笔（描点）
    """
    if state == "S0_IDLE":
        # 步骤一：固定器材 → 手部操作且无测力计
        if hands and moving and dyna_count == 0:
            return "S1_FIXING"
        if dyna_count >= 2:
            return "S2_DUAL_PULL"  # 跳过固定阶段直接拉
        return "S0_IDLE"

    if state == "S1_FIXING":
        # 固定完成 → 双手拿起两个测力计
        if dyna_count >= 2:
            return "S2_DUAL_PULL"
        return "S1_FIXING"

    if state == "S2_DUAL_PULL":
        # 两力稳定后 → 手换笔描点
        if pencil_seen and not moving:
            return "S3_MARKING"
        if dyna_count == 1:
            return "S4_SOLO_PULL"  # 直接进入单力
        return "S2_DUAL_PULL"

    if state == "S3_MARKING":
        # 描点完成 → 单测力计
        if dyna_count == 1:
            return "S4_SOLO_PULL"
        if dyna_count >= 2 and moving:
            return "S2_DUAL_PULL"  # 回到双拉（可能新一轮）
        return "S3_MARKING"

    if state == "S4_SOLO_PULL":
        # 单力稳定 → 验证时刻
        if not moving and not hands and dyna_count == 1:
            return "S5_SOLO_VERIFY"
        if dyna_count >= 2:
            return "S2_DUAL_PULL"  # 新一轮实验
        return "S4_SOLO_PULL"

    if state == "S5_SOLO_VERIFY":
        # 验证完成 → 双测力计重新开始（重复实验）或继续验证
        if dyna_count >= 2:
            return "S2_DUAL_PULL"
        if moving and hands:
            return "S4_SOLO_PULL"
        return "S5_SOLO_VERIFY"

    return state


def _run_semantic_keyframes(task_id, video_path, experiment="spring"):
    """后台线程：语义关键帧检测"""
    try:
        task_store.update(task_id,
            status='processing',
            message='加载模型，开始语义分析...',
        )

        import cv2, numpy as np, time
        from collections import deque

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 自适应抽帧：长视频最多处理 ~600 帧
        skip = max(5, total_frames // 600)
        total_steps = total_frames // skip
        task_store.update(task_id,
            message=f'视频 {total_frames} 帧，抽帧间隔 {skip}',
        )

        # 光流检测
        prev_gray = None
        prev_pts = None
        still_counter = 0

        state = "S0_INIT" if experiment != "parallelogram" else "S0_IDLE"
        iteration = 0
        keyframes = []
        frame_idx = processed = 0

        # 失误检测计数器（平行四边形实验）
        violations = {
            "collinear": 0,      # 共线错误：两测力计位置过近（无法测夹角）
            "pullback": 0,       # 回拉动作：到达稳定后短时间又大幅运动
            "unstable": 0,       # 读数不稳定：稳定帧过短
            "mark_deviation": 0, # 方向描反：描点阶段无铅笔
        }
        stable_frames_short = 0  # 稳定帧数过短的计数
        last_stable_time = 0
        dyna_positions = []  # 测力计位置历史（估夹角用）
        state_objects = {}   # 各状态期间检测到的器材（弹簧实验器材分判定用）
        cur_obj_state = None

        while True:
            ret, frame = cap.read()
            if not ret: break
            if frame_idx % skip != 0:
                frame_idx += 1
                continue

            processed += 1
            ts = round(frame_idx / fps, 1)

            # 轻量光流
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            is_moving = True
            if prev_gray is not None and prev_pts is not None:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, prev_pts, None, winSize=(21,21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                if next_pts is not None and status is not None:
                    good = next_pts[status==1]
                    old = prev_pts[status==1]
                    if len(good) > 0:
                        # 运动点占比判据（对局部运动比平均位移更敏感）
                        disp = np.sqrt(np.sum((good - old)**2, axis=1))
                        moving_ratio = float(np.mean(disp > 1.0))  # 位移>1px的点占比
                        if moving_ratio > 0.08:  # 超过8%的点在动
                            still_counter = 0
                        else:
                            still_counter += 1
                    else:
                        still_counter += 1
                    is_moving = still_counter < 3
                    prev_pts = good.reshape(-1,1,2)
            else:
                # 初始化采样点
                pts = [[x,y] for y in range(0,h,20) for x in range(0,w,20)]
                prev_pts = np.array(pts, dtype=np.float32).reshape(-1,1,2)
            prev_gray = gray

            # 物体检测（状态机打分：平行四边形数测力计，弹簧实验器材匹配）
            # 每 3 帧跑一次 YOLO + 小图推理，提速
            # 打分用物理专用模型（physics_detector_v3），无专用模型时回退主模型
            objs = []
            if experiment in ("parallelogram", "spring") and processed % 3 == 0:
                try:
                    small = cv2.resize(frame, (480, int(480 * h / w)))
                    det_model = physics_obj_model if physics_obj_model is not None else obj_model
                    yr = det_model(small, conf=0.4, verbose=False, imgsz=416)
                    for r in yr:
                        if r.boxes is None: continue
                        for box in r.boxes:
                            conf = float(box.conf[0])
                            if conf > 0.4:
                                objs.append(det_model.names.get(int(box.cls[0]), ""))
                    # 23类主模型也参与打分：只追加非物理类（物理类由专用模型负责，避免测力计重复计数）
                    if obj_model is not None and obj_model is not det_model:
                        physics_names = set(det_model.names.values())
                        yr_lab = obj_model(small, conf=0.4, verbose=False, imgsz=416)
                        for r in yr_lab:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                if float(box.conf[0]) > 0.4:
                                    nm = obj_model.names.get(int(box.cls[0]), "")
                                    if nm not in physics_names:
                                        objs.append(nm)
                    if chem_model is not None:
                        yr2 = chem_model(small, conf=0.4, verbose=False, imgsz=416)
                        for r in yr2:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                conf = float(box.conf[0])
                                if conf > 0.4:
                                    objs.append(chem_model.names.get(int(box.cls[0]), ""))
                    if chem_bio_model is not None:
                        yr3 = chem_bio_model(small, conf=0.4, verbose=False, imgsz=416)
                        for r in yr3:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                conf = float(box.conf[0])
                                if conf > 0.4:
                                    objs.append(chem_bio_model.names.get(int(box.cls[0]), ""))
                except:
                    pass
            # 直接检测 dynamometer 类（v3 模型已训练）
            dyna_count = sum(1 for o in objs if o == "dynamometer")
            pencil_seen = any("pencil" in o for o in objs)

            # 手部检测（每3帧，平行四边形实验需要手部动作信号）
            has_hands = False
            if experiment == "parallelogram" and processed % 3 == 0:
                try:
                    from mediapipe.tasks.python.vision.core.image import Image as MI2, ImageFormat as MIF2
                    mp_img2 = MI2(image_format=MIF2.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    hr2 = hand_lm.detect(mp_img2)
                    has_hands = bool(hr2.hand_landmarks)
                except:
                    pass

            # 状态机（按实验类型分支）
            prev_state = state
            if experiment == "parallelogram":
                state = _parallelogram_transition(state, is_moving, has_hands, dyna_count, pencil_seen)
                labels = PARALLELOGRAM_EXPERIMENT["labels"]
                if state == "S2_DUAL_PULL" and state != prev_state:
                    iteration += 1
            else:
                if state == "S0_INIT":
                    state = "S1_ZEROING"
                elif state == "S1_ZEROING":
                    if not is_moving: state = "S2_EQUILIBRIUM"; iteration = 0
                elif state == "S2_EQUILIBRIUM":
                    if is_moving: state = "S3_LOADING"
                elif state == "S3_LOADING":
                    if not is_moving: state = "S4_STABLE"; iteration += 1
                elif state == "S4_STABLE":
                    if is_moving: state = "S3_LOADING"
                labels = SPRING_EXPERIMENT["labels"]

            # 器材记录：按状态累积检测到的器材（供弹簧实验器材分判定）
            if state != cur_obj_state:
                cur_obj_state = state
                state_objects.setdefault(state, [])
            if cur_obj_state:
                for o in objs:
                    if o not in state_objects[cur_obj_state]:
                        state_objects[cur_obj_state].append(o)

            # 平行四边形：失误检测
            if experiment == "parallelogram":
                # 共线错误：两测力计位置水平距离过近
                if len(dyna_positions) >= 2:
                    dx = abs(dyna_positions[0] - dyna_positions[1])
                    if dx < 60:  # 像素距离过近 → 夹角接近0或180
                        violations["collinear"] += 1
                # 回拉动作：稳定后很快又运动且运动剧烈
                if not is_moving and state == "S5_SOLO_VERIFY":
                    last_stable_time = ts
                if is_moving and state == "S5_SOLO_VERIFY" and last_stable_time > 0:
                    if ts - last_stable_time < 1.5:
                        violations["pullback"] += 1
                # 读数不稳定：稳定时间过短
                if not is_moving and state in ("S2_DUAL_PULL", "S4_SOLO_PULL"):
                    stable_frames_short += 1
                # 方向描反：描点阶段没有铅笔
                if state == "S3_MARKING" and not pencil_seen:
                    violations["mark_deviation"] += 1

            if state != prev_state:
                if experiment == "parallelogram":
                    label = PARALLELOGRAM_EXPERIMENT["labels"].get(state, state)
                    if state == "S2_DUAL_PULL" and iteration > 0:
                        label = f"两力拉橡皮筋(第{iteration+1}轮)"
                else:
                    # 弹簧实验：细粒度动作命名（10步语义模板）
                    if state == "S1_ZEROING":
                        label = "安装尺规与悬挂弹簧" if iteration == 0 else "零位对齐"
                    elif state == "S2_EQUILIBRIUM":
                        label = "挂初始底码"
                    elif state == "S3_LOADING":
                        label = "持码待挂" if iteration == 0 else f"叠加槽码(第{iteration}次)"
                    elif state == "S4_STABLE":
                        label = "初次静止读数" if iteration == 1 else f"再次静止读数(第{iteration}次)"
                    else:
                        label = "实验准备"
                keyframes.append({"index": len(keyframes)+1, "time": ts, "state": state, "label": label})

            if processed % 60 == 0:
                task_store.update(task_id,
                    progress=int(processed / total_steps * 95),
                    message=f'语义分析: {processed}/{total_steps} 帧, {len(keyframes)} 个关键帧',
                )

            frame_idx += 1

        cap.release()

        # ============================================================
        # 步骤评分：基于语义状态序列给每个步骤打分
        # ============================================================
        if experiment == "parallelogram":
            step_defs = [
                {"state": "S1_FIXING", "name": "固定器材"},
                {"state": "S2_DUAL_PULL", "name": "两力拉橡皮筋"},
                {"state": "S3_MARKING", "name": "描点记录"},
                {"state": "S4_SOLO_PULL", "name": "单力拉至同一点"},
                {"state": "S5_SOLO_VERIFY", "name": "验证节点重合"},
            ]
            state_order = ["S1_FIXING", "S2_DUAL_PULL", "S3_MARKING", "S4_SOLO_PULL", "S5_SOLO_VERIFY"]
            # 允许循环：重复实验时回到 S2
            loop_allowed = ("S2_DUAL_PULL", "S3_MARKING", "S4_SOLO_PULL", "S5_SOLO_VERIFY")
        else:
            step_defs = [
                {"state": "S1_ZEROING", "name": "安装尺规与悬挂弹簧"},
                {"state": "S2_EQUILIBRIUM", "name": "挂初始底码"},
                {"state": "S3_LOADING", "name": "叠加槽码"},
                {"state": "S4_STABLE", "name": "静止读数"},
            ]
            state_order = ["S1_ZEROING", "S2_EQUILIBRIUM", "S3_LOADING", "S4_STABLE"]
            loop_allowed = ("S3_LOADING", "S4_STABLE")

        # 收集每个状态的时长
        state_durations = {}
        for i, kf in enumerate(keyframes):
            start = kf["time"]
            end = keyframes[i+1]["time"] if i+1 < len(keyframes) else total_frames / fps
            st = kf["state"]
            state_durations[st] = state_durations.get(st, 0) + (end - start)

        # 检查状态顺序是否正确
        seen_states = [kf["state"] for kf in keyframes]
        order_ok = all(
            state_order.index(seen_states[i]) <= state_order.index(seen_states[i+1])
            or seen_states[i+1] in loop_allowed  # 允许循环回退
            for i in range(len(seen_states)-1)
        ) if seen_states and all(s in state_order for s in seen_states) else False

        # 计算循环次数
        if experiment == "parallelogram":
            cycle_count = sum(1 for s in seen_states if s == "S2_DUAL_PULL")
        else:
            cycle_count = sum(1 for s in seen_states if s == "S4_STABLE")

        # 弹簧实验各步骤的预期器材（器材分判定，与通用分析器 +10/-8 规则一致）
        spring_step_objects = {
            "S1_ZEROING": ["dynamometer", "ruler"],
            "S2_EQUILIBRIUM": ["weight"],
            "S3_LOADING": ["weight"],
            "S4_STABLE": ["dynamometer", "ruler", "weight"],
        }

        # 各步骤评分
        steps_scored = []
        for sdef in step_defs:
            st = sdef["state"]
            dur = state_durations.get(st, 0)
            if st not in seen_states:
                score = 0
                status = "missing"
                comment = "未检测到此步骤"
                issue = "未检测到此步骤"
            else:
                score = 60  # 基础分：检测到该步骤
                status = "detected"
                comment = ""
                issue = None
                # 合理时长加分（最低标准 0s，仅上限约束）
                if dur <= 30:
                    score += 20
                    comment = f"时长合理 ({dur:.1f}s)"
                else:
                    score += 10
                    comment = f"时长偏长 ({dur:.1f}s)"
                # 正确顺序加分
                if order_ok:
                    score += 20
                    comment += "，顺序正确"
                if st == "S4_STABLE" and cycle_count >= 2:
                    score += 10
                    comment += f"，完成{cycle_count}轮测量"
                if experiment == "parallelogram" and st == "S2_DUAL_PULL" and cycle_count >= 2:
                    score += 10
                    comment += f"，完成{cycle_count}轮实验"
                status = "correct" if score >= 90 else ("warning" if score >= 70 else "error")

            # 器材分：弹簧实验按步骤预期器材（专用+主+化学+化生四模型联合检测）
            if experiment == "spring" and st in seen_states:
                expected = spring_step_objects.get(st, [])
                if expected:
                    seen_obj = state_objects.get(st, [])
                    hit = next((o for o in expected if o in seen_obj), None)
                    if hit:
                        score += 10
                        comment += f"，器材分 +10（检测到{hit}）"
                    else:
                        score -= 8
                        comment += "，器材分 -8（未检测到预期器材）"
                status = "correct" if score >= 90 else ("warning" if score >= 70 else "error")

            # 时长合理不算问题；时长偏长/偏短才是问题
            issue = None
            if "时长偏" in comment:
                issue = comment.replace("，顺序正确", "")
            steps_scored.append({
                "state": st,
                "name": sdef["name"],
                "score": min(score, 100),
                "duration": round(dur, 1),
                "status": status,
                "comment": comment,
                "issue": issue,
            })

        # 从关键帧时间序列为每个步骤补 start/end（供情感曲线步骤对齐）
        for s in steps_scored:
            st = s.get("state")
            state_times = [kf["time"] for kf in keyframes if kf["state"] == st]
            if state_times:
                first_t = min(state_times)
                # end = 下一个状态变化的时间或视频结束
                next_t = None
                for kf in keyframes:
                    if kf["time"] > first_t and kf["state"] != st:
                        next_t = kf["time"]
                        break
                s["start"] = round(first_t, 1)
                s["end"] = round(next_t if next_t else total_frames / fps, 1)

        # 总体评分 = 加权平均
        total_score = sum(s["score"] for s in steps_scored) / len(steps_scored)

        # ============================================================
        # 平行四边形实验：5维度动作质量评分 + 失误清单
        # ============================================================
        dim_scores = None
        violation_list = []
        if experiment == "parallelogram":
            # 操作规范性：手部动作频繁切换（不稳定持握）→ 扣分
            normativity = max(50, 100 - violations["unstable"] * 2 - violations["pullback"] * 5)
            # 节点控制精度：回拉动作多 → 扣分
            precision = max(40, 100 - violations["pullback"] * 10)
            # 角度控制：共线错误 → 扣分
            angle_control = max(30, 100 - violations["collinear"] * 5)
            # 描点准确性：描点阶段无铅笔 → 扣分
            marking = max(30, 100 - violations["mark_deviation"] * 8)
            # 动作流畅度：稳定帧过短 → 扣分
            fluency = max(40, 100 - max(0, 10 - stable_frames_short) * 3)

            dim_scores = {
                "normativity": round(normativity),
                "precision": round(precision),
                "angle_control": round(angle_control),
                "marking": round(marking),
                "fluency": round(fluency),
                "total": round((normativity + precision + angle_control + marking + fluency) / 5, 1),
            }

            # 失误清单
            violation_names = {
                "collinear": "两绳夹角过小或过大（共线错误）",
                "pullback": "拉过O点后又退回（回拉动作）",
                "unstable": "测力计读数不稳定",
                "mark_deviation": "描点方向与绳套方向偏差过大",
            }
            for vkey, vname in violation_names.items():
                if violations.get(vkey, 0) > 0:
                    violation_list.append({
                        "type": vkey,
                        "name": vname,
                        "count": violations[vkey],
                        "severity": "error" if vkey in ("pullback", "mark_deviation") else "warning",
                    })

        if experiment == "parallelogram":
            summary = (f"检测到 {len(keyframes)} 个语义关键帧。总体评分: {total_score:.0f}/100。"
                       f"完成 {cycle_count} 轮双测力计-单测力计采集。" +
                       ("状态顺序正常。" if order_ok else "注意：状态顺序存在异常。") +
                       (f" 发现 {len(violation_list)} 类操作失误。" if violation_list else " 未发现明显失误。"))
        else:
            summary = (f"检测到 {len(keyframes)} 个语义关键帧。总体评分: {total_score:.0f}/100。"
                       f"完成 {cycle_count} 轮加载-稳态循环。" +
                       ("状态顺序正常。" if order_ok else "注意：状态顺序存在异常。"))

        result = {
            "videoPath": video_path, "totalFrames": total_frames, "fps": fps,
            "experiment": experiment,
            "experimentName": PARALLELOGRAM_EXPERIMENT["name"] if experiment == "parallelogram" else SPRING_EXPERIMENT["name"],
            "keyframeCount": len(keyframes), "keyframes": keyframes,
            "steps": steps_scored,
            "overallScore": round(total_score, 1),
            "cycleCount": cycle_count,
            "summary": summary,
        }
        if dim_scores:
            result["dimensionScores"] = dim_scores
            result["violations"] = violation_list
            result["actionSequence"] = [kf["state"] for kf in keyframes]

        # 情感识别 + 实验室安全检测
        task_store.update(task_id,
            message='情感识别与安全检测中...',
        )
        try:
            emotion_safety = run_emotion_safety_analysis(video_path, steps=steps_scored)
            result["emotionAnalysis"] = emotion_safety["emotionAnalysis"]
            result["safetyAnalysis"] = emotion_safety["safetyAnalysis"]
        except Exception as e:
            print("emotion_safety failed:", e)

        task_store.update(task_id,
            status='completed',
            progress=100,
            message=f'完成！{len(keyframes)} 个关键帧，总体评分 {total_score:.0f}',
            result=result,
        )
    except Exception as e:
        traceback.print_exc()
        task_store.update(task_id,
            status='error',
            message=str(e),
        )


# ============================================================
# 自定义实验类型 CRUD + 通用分析（SQLite 存储 + 用户隔离）
# ============================================================

import sqlite3

CUSTOM_DB_FILE = PROJECT_DIR / "experiments.db"
CUSTOM_EXP_LOCK = threading.Lock()


def _db():
    """获取 SQLite 连接（线程本地）"""
    conn = sqlite3.connect(str(CUSTOM_DB_FILE), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db():
    with CUSTOM_EXP_LOCK:
        conn = _db()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS custom_experiments (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                subject TEXT DEFAULT 'physics',
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                steps TEXT DEFAULT '[]',
                created_at TEXT DEFAULT ''
            )
        """)
        # 迁移：旧表加 subject 列
        try:
            conn.execute("ALTER TABLE custom_experiments ADD COLUMN subject TEXT DEFAULT 'physics'")
        except:
            pass
        conn.execute("CREATE INDEX IF NOT EXISTS idx_user ON custom_experiments(user_id)")
        conn.commit()
        conn.close()


_init_db()

# 动作类型词汇表（用户可选，映射到可检测信号）
# 覆盖物理/化学/生物三类实验的基本动作
ACTION_TYPE_SIGNALS = {
    # --- 通用 ---
    "grasp":    {"hands": True,  "moving": True},   # 拿取器材
    "connect":  {"hands": True,  "moving": True},   # 连接安装/组装
    "operate":  {"hands": True,  "moving": True},   # 操作调整
    "pull":     {"hands": True,  "moving": True},   # 拉/压/施力
    "release":  {"hands": False, "moving": True},   # 释放
    "observe":  {"hands": False, "moving": False},  # 观察静止
    "record":   {"hands": True,  "moving": False},  # 读数记录
    "repeat":   {"hands": None,  "moving": None},   # 重复循环标记
    # --- 化学实验 ---
    "pour":     {"hands": True,  "moving": True},   # 倾倒量取液体
    "drip":     {"hands": True,  "moving": True},   # 滴加试剂/滴定
    "heat":     {"hands": None,  "moving": False},  # 加热（长时间等待）
    "stir":     {"hands": True,  "moving": True},   # 搅拌
    "filter":   {"hands": True,  "moving": True},   # 过滤分离
    "weigh":    {"hands": True,  "moving": True},   # 称量
    "wash":     {"hands": True,  "moving": True},   # 清洗整理
    "mix":      {"hands": True,  "moving": True},   # 加入混合试剂
    "wear":     {"hands": True,  "moving": True},   # 穿戴防护装备
    # --- 生物实验 ---
    "grind":    {"hands": True,  "moving": True},   # 研磨
    "cut":      {"hands": True,  "moving": True},   # 切片/制片
    "mount":    {"hands": True,  "moving": True},   # 取镜安放/装片
}

# 中文关键词 → 动作类型（按优先级，首个命中生效）
KEYWORD_ACTION_MAP = [
    # (动作类型, [关键词列表])
    ("record",   ["记录", "读取", "读数", "测量", "计时", "描点", "画", "绘", "计算", "记下", "标注", "数据"]),
    ("drip",     ["滴定", "滴加", "滴入", "滴"]),
    ("heat",     ["加热", "水浴", "煮沸", "沸腾", "温水", "高温"]),
    ("stir",     ["搅拌", "搅匀", "搅"]),
    ("filter",   ["过滤", "滤", "分离提纯"]),
    ("grind",    ["研磨", "研钵", "磨"]),
    ("weigh",    ["称量", "称重", "称"]),
    ("wash",     ["清洗", "洗涤", "整理", "归位", "处理废液", "整理器材"]),
    ("wear",     ["穿戴", "防护", "戴手套", "口罩"]),
    ("cut",      ["切片", "装片", "制片", "取材", "临时装"]),
    ("mount",    ["安放", "取镜", "对光", "玻片", "标本"]),
    ("pour",     ["倒入", "量取", "倒", "注入", "倾"]),
    ("mix",      ["加入", "混合", "混匀", "配制"]),
    ("release",  ["释放", "松开", "放下", "放手", "断开", "停止加载", "停止"]),
    ("pull",     ["拉", "压", "推", "施力", "牵引", "拔"]),
    ("connect",  ["固定", "安装", "连接", "放置", "悬挂", "挂", "装", "夹持", "夹", "接线", "接入", "组装"]),
    ("grasp",    ["拿", "取", "持", "握", "抓", "手持", "收集"]),
    ("operate",  ["调节", "调整", "操作", "转动", "移动", "启动", "闭合", "打开", "放入", "设置", "检查", "确认量程"]),
    ("observe",  ["观察", "等待", "静置", "静止", "稳定", "看", "确认", "现象"]),
    ("repeat",   ["重复", "再次", "依次", "循环", "逐次", "继续", "半滴"]),
]


def map_step_to_action(step_text):
    """把中文步骤描述自动映射为动作类型
    如: '固定支架并悬挂摆球' → connect
        '读取并记录数据' → record
        '等待弹簧静止' → observe
    """
    if not step_text:
        return "operate"
    for action_type, keywords in KEYWORD_ACTION_MAP:
        for kw in keywords:
            if kw in step_text:
                return action_type
    return "operate"  # 默认操作类


def key_steps_to_custom_steps(key_steps):
    """把前端实验的 keySteps（字符串列表）转为通用分析器步骤格式"""
    if isinstance(key_steps, str):
        key_steps = [key_steps]
    steps = []
    for i, text in enumerate(key_steps):
        if not text:
            continue
        steps.append({
            "name": text if isinstance(text, str) else str(text),
            "actionType": map_step_to_action(text),
            "keywords": "",
        })
    return steps


# ============================================================
# 评分标准配置
# ============================================================

# 每种动作类型的"合理时长"范围（秒）—— 自动调整时长标准
# 最低标准统一为 0s：只要检测到动作就不因时长过短扣分
ACTION_DURATION_RANGES = {
    # 通用
    "grasp":   (0, 30),    # 拿取器材：快速动作
    "connect": (0, 60),    # 连接安装：较费时
    "operate": (0, 60),    # 操作调整：中等
    "pull":    (0, 30),    # 拉压施力：快速
    "release": (0, 10),    # 释放物体：瞬间
    "observe": (0, 300),   # 观察静止：可以很久（等待）
    "record":  (0, 120),   # 读数记录：较费时
    "repeat":  (0, 30),    # 循环标记
    # 化学
    "pour":    (0, 60),    # 倾倒量取
    "drip":    (0, 180),   # 滴加/滴定：需要耐心
    "heat":    (0, 1800),  # 加热：可以很久（水浴/沸腾）
    "stir":    (0, 60),    # 搅拌
    "filter":  (0, 600),   # 过滤分离：等待滤液
    "weigh":   (0, 120),   # 称量
    "wash":    (0, 180),   # 清洗整理
    "mix":     (0, 60),    # 加入混合
    "wear":    (0, 60),    # 穿戴防护
    # 生物
    "grind":   (0, 600),   # 研磨：需要时间
    "cut":     (0, 600),   # 切片制片：精细操作
    "mount":   (0, 60),    # 取镜安放/装片
}

# 手部检测严格程度 → 未检测到手的扣分
HAND_STRICTNESS_PENALTY = {
    "strict":  -20,   # 严格：没检测到手就重扣
    "normal":  -10,   # 正常：标准扣分
    "lenient": 0,     # 宽松：不扣分
}

# 对象感知动作区分：动作类型 → 该动作应出现的器材
# 若片段中检测到对应器材 → 加置信分；缺少 → 减分
ACTION_OBJECT_HINTS = {
    # 物理
    "pull":     ["dynamometer"],                       # 拉压施力：弹簧测力计
    "weigh":    ["balance", "electronic_balance", "weight"],
    "record":   ["ruler", "caliper", "micrometer", "stopwatch", "thermometer"],
    # 化学
    "drip":     ["dropper", "burette", "pipette"],    # 滴定/滴加：滴管/滴定管
    "pour":     ["beaker", "conical_flask", "graduated_cylinder", "volumetric_flask"],
    "heat":     ["alcohol_lamp"],                      # 加热：酒精灯
    "stir":     ["glass_rod", "beaker"],
    "filter":   ["funnel", "beaker", "test_tube"],
    "mix":      ["test_tube", "beaker", "conical_flask", "test_tube_rack"],
    # 生物
    "grind":    ["mortar", "tweezers", "petri_dish", "evaporating_dish"],
    "cut":      ["glass_slide", "coverslip", "microscope", "dissecting_scissors", "scalpel"],
    "mount":    ["microscope", "glass_slide", "magnifier", "inoculation_loop"],
}

# 对象命中加分 / 缺失扣分
OBJECT_HINT_BONUS = 10     # 检测到预期器材 +10
OBJECT_HINT_PENALTY = -8   # 预期器材全部缺失 -8


def object_hint_adjustment(action_type, episode_objects):
    """根据片段中检测到的器材调整动作置信度
    返回 (加分/扣分, 注释)
    """
    hints = ACTION_OBJECT_HINTS.get(action_type)
    if not hints or not episode_objects:
        return 0, ""
    objs_lower = [o.lower() for o in episode_objects]
    hit = any(h in objs_lower for h in hints)
    if hit:
        matched = next((o for o in episode_objects if o.lower() in hints), hints[0])
        return OBJECT_HINT_BONUS, f"（检测到{matched}）"
    return OBJECT_HINT_PENALTY, "（未检测到预期器材）"


def get_duration_range(action_type, analysis_config=None):
    """获取某动作类型的合理时长范围
    analysis_config 可覆盖: {durationMin, durationMax, durationScale}
    durationScale: 全局缩放（如化学实验整体放宽 1.5 倍）
    """
    base_min, base_max = ACTION_DURATION_RANGES.get(action_type, (2, 30))
    if analysis_config:
        if analysis_config.get("durationMin") is not None:
            base_min = float(analysis_config["durationMin"])
        if analysis_config.get("durationMax") is not None:
            base_max = float(analysis_config["durationMax"])
        scale = float(analysis_config.get("durationScale", 1.0))
        base_min, base_max = base_min * scale, base_max * scale
    return base_min, base_max


def score_duration(dur, action_type, analysis_config=None):
    """按时长打分，返回 (加分, 注释)"""
    dmin, dmax = get_duration_range(action_type, analysis_config)
    if dmin <= dur <= dmax:
        return 20, f"时长合理 ({dur:.1f}s)"
    if dur > dmax:
        return 10, f"时长偏长 ({dur:.1f}s, 标准{dmin}-{dmax:.0f}s)"
    return 5, f"时长偏短 ({dur:.1f}s, 标准{dmin}-{dmax:.0f}s)"


@app.route('/api/experiments/custom', methods=['GET'])
def list_custom_experiments():
    """列出某用户某学科的自定义实验
    query: userId（可选，缺省返回全部用户）
    query: subject（可选，physics/chemistry/biology，缺省返回全部学科）
    """
    user_id = request.args.get("userId", "")
    subject = request.args.get("subject", "")

    conditions = []
    params = []
    if user_id:
        conditions.append("user_id = ?")
        params.append(user_id)
    if subject:
        conditions.append("subject = ?")
        params.append(subject)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    with CUSTOM_EXP_LOCK:
        conn = _db()
        try:
            rows = conn.execute(
                f"SELECT * FROM custom_experiments {where} ORDER BY created_at DESC",
                tuple(params)).fetchall()
        finally:
            conn.close()

    experiments = [{
        "id": r["id"], "name": r["name"], "description": r["description"],
        "steps": json.loads(r["steps"]), "createdAt": r["created_at"],
        "userId": r["user_id"], "subject": r["subject"] or "physics",
    } for r in rows]
    return jsonify({"experiments": experiments})


@app.route('/api/experiments/custom', methods=['POST'])
def create_custom_experiment():
    """创建自定义实验
    body: {userId, subject, name, description, steps: [{name, actionType, keywords}]}
    """
    data = request.get_json()
    user_id = (data.get("userId") or "anonymous").strip()[:64]
    subject = (data.get("subject") or "physics").strip()[:32]
    name = data.get("name", "").strip()
    steps = data.get("steps", [])
    if not name:
        return jsonify({"error": "实验名称不能为空"}), 400
    if not steps or len(steps) < 2:
        return jsonify({"error": "至少需要2个步骤"}), 400
    for s in steps:
        if not s.get("name"):
            return jsonify({"error": "步骤名称不能为空"}), 400
        at = s.get("actionType", "operate")
        if at not in ACTION_TYPE_SIGNALS:
            return jsonify({"error": f"无效动作类型: {at}"}), 400

    exp = {
        "id": uuid.uuid4().hex[:8],
        "user_id": user_id,
        "subject": subject,
        "name": name,
        "description": data.get("description", ""),
        "steps": [{
            "name": s["name"],
            "actionType": s.get("actionType", "operate"),
            "keywords": s.get("keywords", ""),
        } for s in steps],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with CUSTOM_EXP_LOCK:
        conn = _db()
        try:
            conn.execute(
                "INSERT INTO custom_experiments (id, user_id, subject, name, description, steps, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (exp["id"], exp["user_id"], exp["subject"], exp["name"], exp["description"],
                 json.dumps(exp["steps"], ensure_ascii=False), exp["created_at"]))
            conn.commit()
        finally:
            conn.close()

    return jsonify({"success": True, "experiment": {
        "id": exp["id"], "name": exp["name"], "description": exp["description"],
        "steps": exp["steps"], "createdAt": exp["created_at"],
        "userId": exp["user_id"], "subject": exp["subject"],
    }})


@app.route('/api/experiments/custom/<exp_id>', methods=['PUT'])
def update_custom_experiment(exp_id):
    """更新自定义实验（仅创建者可改）
    body: {userId, name, description, steps}
    """
    data = request.get_json()
    user_id = (data.get("userId") or "").strip()[:64]
    name = data.get("name", "").strip()
    steps = data.get("steps", [])
    if not name:
        return jsonify({"error": "实验名称不能为空"}), 400
    if not steps or len(steps) < 2:
        return jsonify({"error": "至少需要2个步骤"}), 400
    for s in steps:
        if not s.get("name"):
            return jsonify({"error": "步骤名称不能为空"}), 400
        at = s.get("actionType", "operate")
        if at not in ACTION_TYPE_SIGNALS:
            return jsonify({"error": f"无效动作类型: {at}"}), 400

    with CUSTOM_EXP_LOCK:
        conn = _db()
        try:
            # 校验所有权
            row = conn.execute(
                "SELECT user_id FROM custom_experiments WHERE id = ?", (exp_id,)).fetchone()
            if row is None:
                return jsonify({"error": "实验不存在"}), 404
            if user_id and row["user_id"] != user_id:
                return jsonify({"error": "无权修改此实验"}), 403

            steps_json = json.dumps([{
                "name": s["name"].strip(),
                "actionType": s.get("actionType", "operate"),
                "keywords": s.get("keywords", ""),
            } for s in steps], ensure_ascii=False)

            conn.execute(
                "UPDATE custom_experiments SET name = ?, description = ?, steps = ? WHERE id = ?",
                (name, data.get("description", "").strip(), steps_json, exp_id))
            conn.commit()

            updated = conn.execute(
                "SELECT * FROM custom_experiments WHERE id = ?", (exp_id,)).fetchone()
        finally:
            conn.close()

    return jsonify({"success": True, "experiment": {
        "id": updated["id"], "name": updated["name"], "description": updated["description"],
        "steps": json.loads(updated["steps"]), "createdAt": updated["created_at"],
        "userId": updated["user_id"], "subject": updated["subject"] or "physics",
    }})


@app.route('/api/experiments/custom/<exp_id>', methods=['DELETE'])
def delete_custom_experiment(exp_id):
    """删除实验（仅创建者可删）"""
    user_id = request.args.get("userId", "")
    with CUSTOM_EXP_LOCK:
        conn = _db()
        try:
            if user_id:
                cur = conn.execute(
                    "DELETE FROM custom_experiments WHERE id = ? AND user_id = ?",
                    (exp_id, user_id))
            else:
                cur = conn.execute("DELETE FROM custom_experiments WHERE id = ?", (exp_id,))
            conn.commit()
            deleted = cur.rowcount
        finally:
            conn.close()
    if deleted == 0:
        return jsonify({"error": "实验不存在或无权删除"}), 404
    return jsonify({"success": True})


def run_emotion_safety_analysis(video_path, steps=None, max_samples=60):
    """情感识别 + 实验室安全检测（在关键帧分析之后调用）
    采样视频帧 → 情绪ViT + 安全YOLO + 姿态/行为MLP → 聚合结果与步骤时序联动
    """
    import emotion_safety as es
    es.load_models()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 均匀采样帧索引（保证采样密度覆盖全片，最高60采样点）
    sample_step = max(1, total_frames // max_samples)
    sample_indices = list(range(0, total_frames, sample_step))[:max_samples]

    emotion_timeline = []   # [{time, formattedTime, emotion, label, confidence, probabilities, stepIndex, stepName}]
    safety_objects = []     # [{time, label, confidence}]
    posture_timeline = []   # [{time, posture, label, confidence}]
    behavior_windows = []   # [{time, behavior, label, confidence}]

    pose_window = []  # 行为时序窗口（最多12帧）
    previous_emotion_probs = None
    previous_emotion_ts = None

    for fidx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if not ret:
            continue
        ts = round(fidx / fps, 1)
        mins = int(ts // 60)
        secs = int(ts % 60)
        formatted_time = f"{mins:02d}:{secs:02d}"

        # 匹配对应实验步骤（区间匹配 + 最近步骤回退）
        current_step_name = None
        current_step_idx = None
        if steps:
            # 1. 区间匹配
            for idx, s in enumerate(steps, 1):
                s_start = s.get("start")
                s_end = s.get("end")
                if s_start is not None and s_end is not None and s_start <= ts <= s_end:
                    current_step_name = s.get("name", f"步骤 {idx}")
                    current_step_idx = idx
                    break
            # 2. 回退：落在区间外时取时间最近的步骤
            if current_step_name is None:
                best_idx, best_dist = None, float("inf")
                for idx, s in enumerate(steps, 1):
                    s_start = s.get("start")
                    s_end = s.get("end")
                    if s_start is None and s_end is None:
                        continue
                    if s_start is not None and s_end is not None:
                        mid = (s_start + s_end) / 2
                    elif s_start is not None:
                        mid = s_start
                    else:
                        mid = s_end
                    d = abs(ts - mid)
                    if d < best_dist:
                        best_dist, best_idx = d, idx
                if best_idx is not None:
                    current_step_name = steps[best_idx - 1].get("name", f"步骤 {best_idx}")
                    current_step_idx = best_idx

        # Pose
        from mediapipe.tasks.python.vision.core.image import Image as EI, ImageFormat as EIF
        mp_img = EI(image_format=EIF.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pr = pose_lm.detect(mp_img)
        pose_lms = pr.pose_landmarks[0] if pr.pose_landmarks else None

        # 情感（ViT + MediaPipe 面部动作校正 + 连续帧平滑）
        try:
            face, blendshapes = es.get_face_features(frame)
            if face is None:
                # YuNet 人脸检测（1.45倍扩展）→ Pose 关键点回退
                face = es._emotion_model.detect_face(frame, pose_lms)
            if face is not None:
                _, _, _, vit_probs = es._emotion_model.predict(face)
                time_delta = None if previous_emotion_ts is None else ts - previous_emotion_ts
                kind, label, conf, probs, signals = es.refine_emotion_prediction(
                    vit_probs,
                    blendshapes=blendshapes,
                    previous_probabilities=previous_emotion_probs,
                    time_delta=time_delta,
                )
                previous_emotion_probs = probs
                previous_emotion_ts = ts
                emotion_timeline.append({
                    "time": ts,
                    "formattedTime": formatted_time,
                    "emotion": kind,
                    "label": label,
                    "confidence": conf,
                    "probabilities": probs,
                    "signals": signals,
                    "stepIndex": current_step_idx,
                    "stepName": current_step_name or (f"步骤 {current_step_idx}" if current_step_idx else "实验阶段")
                })
        except Exception as e:
            print("emotion frame failed:", e)

        if pose_lms is not None:
            # 姿态特征 → MLP
            try:
                feats = es.extract_posture_features(pose_lms)
                kind, conf, label, summary = es._posture_model.predict(feats)
                if conf >= 0.30:
                    posture_timeline.append({
                        "time": ts, "posture": kind, "label": label,
                        "confidence": round(conf, 3)})
            except:
                pass

            # 行为窗口
            pose_window.append(pose_lms)
            if len(pose_window) >= 12:
                try:
                    feats = es.extract_behavior_features(pose_window)
                    kind, conf, label, summary = es._behavior_model.predict(feats)
                    if kind != "normal" and conf >= 0.55:
                        behavior_windows.append({
                            "time": ts, "behavior": kind, "label": label,
                            "confidence": round(conf, 3)})
                except:
                    pass
                pose_window = pose_window[-6:]  # 半重叠滑动

        # 安全物品 YOLO
        try:
            dets = es._safety_model.detect(frame)
            for d in dets:
                safety_objects.append({"time": ts, **d})
        except:
            pass

    cap.release()

    # ============ 聚合 ============
    emotion_labels = {
        "anger": "愤怒", "disgust": "厌恶", "fear": "恐惧",
        "happiness": "开心", "neutral": "中性",
        "sadness": "悲伤", "surprise": "惊讶",
        "uncertain": "不确定",
    }

    # 情绪汇总
    emotion_counts = {}
    for e in emotion_timeline:
        emotion_counts[e["emotion"]] = emotion_counts.get(e["emotion"], 0) + 1
    confident_counts = {
        kind: count for kind, count in emotion_counts.items()
        if kind != "uncertain"
    }
    if confident_counts:
        dominant = max(confident_counts, key=confident_counts.get)
        dominant_info = next((e for e in emotion_timeline if e["emotion"] == dominant), emotion_timeline[0])
    else:
        dominant = "uncertain"
        dominant_info = {"label": "表情不确定"}

    # 按步骤生成情绪诊断汇总
    step_summaries = []
    if steps:
        for idx, s in enumerate(steps, 1):
            s_name = s.get("name", f"步骤 {idx}")
            s_start = s.get("start", 0)
            s_end = s.get("end", 0)
            # 查找落在此步骤区间的采样点
            step_pts = [
                pt for pt in emotion_timeline
                if pt.get("stepIndex") == idx or (s_start <= pt.get("time", -1) <= s_end)
            ]
            if step_pts:
                pt_counts = {}
                sum_neutral = 0.0
                sum_negative = 0.0   # 愤怒+恐惧+悲伤+厌恶
                sum_happy = 0.0
                for pt in step_pts:
                    em = pt["emotion"]
                    pt_counts[em] = pt_counts.get(em, 0) + 1
                    pr = pt.get("probabilities", {})
                    sum_neutral += pr.get("neutral", 0.0)
                    sum_negative += (pr.get("anger", 0.0) + pr.get("fear", 0.0)
                                     + pr.get("sadness", 0.0) + pr.get("disgust", 0.0))
                    sum_happy += pr.get("happiness", 0.0)
                confident_step_counts = {
                    kind: count for kind, count in pt_counts.items()
                    if kind != "uncertain"
                }
                dom_kind = (
                    max(confident_step_counts, key=confident_step_counts.get)
                    if confident_step_counts else "uncertain"
                )
                n = len(step_pts)
                avg_neutral = round(sum_neutral / n, 2)
                avg_negative = round(sum_negative / n, 2)
                avg_happy = round(sum_happy / n, 2)

                if dom_kind == "uncertain":
                    diag = "该步骤的可见面部动作证据不足，暂不判断具体表情。"
                elif avg_negative >= 0.35:
                    diag = f"在此步骤中出现较多紧张或负向表情（负向均值 {int(avg_negative*100)}%），可能在操作微调或读数环节存在困难。"
                elif avg_happy >= 0.25:
                    diag = f"在此步骤中表现积极轻松（开心均值 {int(avg_happy*100)}%），操作较为熟练顺利。"
                elif avg_neutral >= 0.60:
                    diag = f"专注度很高（中性/专注均值 {int(avg_neutral*100)}%），操作沉稳有序。"
                else:
                    diag = f"整体表情以{emotion_labels.get(dom_kind, dom_kind)}为主，状态平稳。"
            else:
                dom_kind = "uncertain"
                avg_neutral, avg_negative, avg_happy = 0.0, 0.0, 0.0
                diag = "该步骤时段内人脸未完整入镜或时间较短，无法可靠判断表情。"

            step_summaries.append({
                "stepIndex": idx,
                "name": s_name,
                "startTime": s_start,
                "endTime": s_end,
                "sampleCount": len(step_pts),
                "dominant": dom_kind,
                "dominantLabel": emotion_labels.get(dom_kind, dom_kind),
                "avgCalm": avg_neutral,
                "avgTense": avg_negative,
                "avgHappy": avg_happy,
                "diagnostic": diag,
            })

    # 安全物品汇总
    glove_frames = [s for s in safety_objects if s["class"].startswith("protective")]
    cup_frames = [s for s in safety_objects if "cup" in s["class"] or "drinking" in s["class"]]
    n_samples = len(sample_indices) or 1

    # 姿态汇总
    posture_counts = {}
    for p in posture_timeline:
        posture_counts[p["posture"]] = posture_counts.get(p["posture"], 0) + 1
    posture_risk_frames = [p for p in posture_timeline if p["posture"] == "posture-risk"]

    return {
        "emotionAnalysis": {
            "dominant": dominant,
            "dominantLabel": dominant_info.get("label", emotion_labels.get(dominant, dominant)),
            "distribution": {emotion_labels.get(k, k): v for k, v in emotion_counts.items()},
            "timeline": emotion_timeline,  # 完整时序折线数据，不截断
            "stepSummary": step_summaries,
            "note": "结果仅表示视频中的可见面部动作候选，不代表真实心理状态；证据不足时输出不确定",
        },
        "safetyAnalysis": {
            "gloveDetection": {
                "detected": len(glove_frames) > 0,
                "frames": len(glove_frames),
                "coverage": round(len(glove_frames) / n_samples * 100, 1),
                "detail": "防护手套佩戴检测" if len(glove_frames) > 0 else "未检测到防护手套",
            },
            "beverageAlerts": [
                {"time": c["time"], "label": c["label"], "confidence": c["confidence"]}
                for c in cup_frames[:10]
            ],
            "beverageCount": len(cup_frames),
            "postureRisk": {
                "count": len(posture_risk_frames),
                "timeline": [{"time": p["time"], "confidence": p["confidence"]}
                             for p in posture_risk_frames[:10]],
            },
            "behaviorAlerts": behavior_windows[:10],
            "status": "risk" if (behavior_windows or len(cup_frames) > 2 or len(posture_risk_frames) > 3) else "safe",
        },
    }


def _run_generic_analysis(task_id, video_path, custom_steps, analysis_config=None):
    """通用分析器：无需预置状态机，按用户步骤的语义信号分段打分
    自适应抽帧：无论视频多长，最多处理 ~600 帧，保证 2-3 分钟内完成
    analysis_config: {durationMin, durationMax, durationScale, handStrictness}
    """
    try:
        task_store.update(task_id,
            status='processing',
            message='加载模型，开始通用分析...',
        )

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 自适应抽帧间隔：目标处理帧数 ~600
        MAX_PROCESS_FRAMES = 600
        skip = max(5, total_frames // MAX_PROCESS_FRAMES)
        total_steps = total_frames // skip

        task_store.update(task_id,
            message=f'视频 {total_frames} 帧，抽帧间隔 {skip}，预计处理 {total_steps} 帧',
        )

        # 光流
        prev_gray, prev_pts = None, None
        still_counter = 0

        # 逐帧信号
        frame_signals = []  # {time, hands, moving, objs}

        fidx = processed = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if fidx % skip != 0:
                fidx += 1
                continue
            processed += 1
            ts = round(fidx / fps, 1)

            # 光流
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            is_moving = True
            if prev_gray is not None and prev_pts is not None:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, prev_pts, None, winSize=(21,21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                if next_pts is not None and status is not None:
                    good = next_pts[status==1]
                    old = prev_pts[status==1]
                    if len(good) > 0:
                        # 运动点占比判据（对局部运动比平均位移更敏感）
                        disp = np.sqrt(np.sum((good - old)**2, axis=1))
                        moving_ratio = float(np.mean(disp > 1.0))  # 位移>1px的点占比
                        if moving_ratio > 0.08:  # 超过8%的点在动
                            still_counter = 0
                        else:
                            still_counter += 1
                    else:
                        still_counter += 1
                    is_moving = still_counter < 3
                    prev_pts = good.reshape(-1,1,2)
            else:
                pts = [[x,y] for y in range(0,h,20) for x in range(0,w,20)]
                prev_pts = np.array(pts, dtype=np.float32).reshape(-1,1,2)
            prev_gray = gray

            # 手部（每4帧）+ 物体（每4帧）—— 大视频下保证速度
            has_hands = False
            objs = []
            if processed % 4 == 0:
                try:
                    from mediapipe.tasks.python.vision.core.image import Image as GI, ImageFormat as GIF
                    mp_img = GI(image_format=GIF.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    hr = hand_lm.detect(mp_img)
                    has_hands = bool(hr.hand_landmarks)
                except:
                    pass
                try:
                    small = cv2.resize(frame, (480, int(480 * h / w)))
                    # 物理专用模型（打分用，精度更高）+ 主模型（23类，覆盖化学/生物器材）
                    det_models = []
                    if physics_obj_model is not None and physics_obj_model is not obj_model:
                        det_models.append(physics_obj_model)
                    if obj_model is not None:
                        det_models.append(obj_model)
                    for det_model in det_models:
                        yr = det_model(small, conf=0.4, verbose=False, imgsz=416)
                        for r in yr:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                if float(box.conf[0]) > 0.4:
                                    objs.append(det_model.names.get(int(box.cls[0]), ""))
                    if chem_model is not None:
                        yr2 = chem_model(small, conf=0.4, verbose=False, imgsz=416)
                        for r in yr2:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                if float(box.conf[0]) > 0.4:
                                    objs.append(chem_model.names.get(int(box.cls[0]), ""))
                    if chem_bio_model is not None:
                        yr3 = chem_bio_model(small, conf=0.4, verbose=False, imgsz=416)
                        for r in yr3:
                            if r.boxes is None: continue
                            for box in r.boxes:
                                if float(box.conf[0]) > 0.4:
                                    objs.append(chem_bio_model.names.get(int(box.cls[0]), ""))
                except:
                    pass

            frame_signals.append({"time": ts, "hands": has_hands, "moving": is_moving,
                                  "objs": list(set(objs))})

            if processed % 60 == 0:
                task_store.update(task_id,
                    progress=int(processed / total_steps * 70),
                    message=f'信号提取: {processed}/{total_steps} 帧',
                )

            fidx += 1
        cap.release()

        # ============================================================
        # 分段：连续相同信号标签合并为片段
        # ============================================================
        def signal_label(sig):
            if sig["hands"] and sig["moving"]: return "hand_moving"
            if sig["hands"] and not sig["moving"]: return "hand_still"
            if not sig["hands"] and sig["moving"]: return "obj_moving"
            return "still"

        episodes = []
        if frame_signals:
            cur_label = signal_label(frame_signals[0])
            cur_start = frame_signals[0]["time"]
            cur_objs = set(frame_signals[0]["objs"])
            for sig in frame_signals[1:]:
                lbl = signal_label(sig)
                if lbl == cur_label:
                    cur_objs |= set(sig["objs"])
                else:
                    episodes.append({"label": cur_label, "start": cur_start,
                                     "end": sig["time"], "objects": list(cur_objs)})
                    cur_label, cur_start = lbl, sig["time"]
                    cur_objs = set(sig["objs"])
            episodes.append({"label": cur_label, "start": cur_start,
                             "end": frame_signals[-1]["time"], "objects": list(cur_objs)})

        # ============================================================
        # 步骤对齐：把用户步骤与信号片段贪心匹配
        # ============================================================
        step_scores = []
        keyframes = []
        ep_idx = 0
        for i, step in enumerate(custom_steps):
            at = step.get("actionType", "operate")
            expected = ACTION_TYPE_SIGNALS.get(at, {})
            want_hands = expected.get("hands")
            want_moving = expected.get("moving")

            # 在后续片段中找匹配（手部信号缺失时允许降级匹配）
            match_ep = None
            match_degraded = False  # True = 手部信号降级匹配
            for j in range(ep_idx, len(episodes)):
                ep = episodes[j]
                hands_ok = want_hands is None or (ep["label"] in ("hand_moving", "hand_still")) == want_hands
                moving_ok = want_moving is None or (ep["label"] in ("hand_moving", "obj_moving")) == want_moving
                if hands_ok and moving_ok:
                    match_ep = ep
                    ep_idx = j + 1
                    break
                # 降级：期望手部但没检测到手，只要运动/静止信号对就接受
                if want_hands is True and not hands_ok and moving_ok:
                    match_ep = ep
                    match_degraded = True
                    ep_idx = j + 1
                    break

            if match_ep is None:
                step_scores.append({"name": step["name"], "score": 0, "status": "missing",
                                    "duration": 0, "comment": "", "issue": "未检测到此步骤"})
                continue

            dur = match_ep["end"] - match_ep["start"]
            score = 60  # 基础分
            # 分数构成明细
            detail_parts = ["基础分 +60（检测到该步骤）"]
            # 时长打分（按动作类型自动调整标准，可被 analysis_config 覆盖）
            dur_bonus, comment = score_duration(dur, at, analysis_config)
            score += dur_bonus
            detail_parts.append(f"时长分 {dur_bonus:+d}（{comment}）")
            # 问题收集（时长合理不算问题）
            issues = []
            if "时长偏" in comment:
                issues.append(comment)
            if match_degraded:
                # 手部严格程度决定扣分
                strictness = (analysis_config or {}).get("handStrictness", "normal")
                penalty = HAND_STRICTNESS_PENALTY.get(strictness, -10)
                score += penalty
                detail_parts.append(f"手部分 {penalty:+d}（未检测到手部）")
                if penalty < 0:
                    comment += "（未检测到手部）"
                    issues.append("未检测到手部")
            else:
                score += 10  # 匹配成功加分
                detail_parts.append("匹配分 +10（信号完全匹配）")
            # 对象感知区分：检查片段中是否出现该动作的预期器材
            obj_bonus, obj_comment = object_hint_adjustment(at, match_ep.get("objects", []))
            score += obj_bonus
            comment += obj_comment
            detail_parts.append(f"器材分 {obj_bonus:+d}{obj_comment}")
            if "未检测到预期器材" in obj_comment:
                issues.append("未检测到预期器材")
            status = "correct" if score >= 85 else ("warning" if score >= 65 else "error")

            step_scores.append({"name": step["name"], "score": min(score, 100),
                                "scoreDetail": "；".join(detail_parts),
                                "status": status, "duration": round(dur, 1),
                                "comment": comment,
                                "issue": "；".join(issues) if issues else None,
                                "start": match_ep["start"], "end": match_ep["end"]})
            keyframes.append({"index": i+1, "time": match_ep["start"], "endTime": match_ep["end"],
                              "state": f"CUSTOM_{i+1}", "label": step["name"]})

        overall = round(sum(s["score"] for s in step_scores) / max(1, len(step_scores)), 1)

        # 情感识别 + 实验室安全检测
        task_store.update(task_id,
            message='情感识别与安全检测中...',
        )
        emotion_safety = None
        try:
            emotion_safety = run_emotion_safety_analysis(video_path, steps=step_scores)
        except Exception as e:
            print("emotion_safety failed:", e)

        result = {
            "videoPath": video_path, "totalFrames": total_frames, "fps": fps,
            "experiment": "custom",
            "experimentName": "自定义实验",
            "keyframeCount": len(keyframes), "keyframes": keyframes,
            "steps": step_scores,
            "overallScore": overall,
            "cycleCount": 0,
            "summary": f"通用分析完成。检测到 {len(episodes)} 个动作片段，"
                       f"与 {len(custom_steps)} 个自定义步骤对齐，总体评分 {overall:.0f}/100。",
            "episodes": episodes,
        }
        if emotion_safety:
            result["emotionAnalysis"] = emotion_safety["emotionAnalysis"]
            result["safetyAnalysis"] = emotion_safety["safetyAnalysis"]

        task_store.update(task_id,
            status='completed',
            progress=100,
            message=f'完成！{len(keyframes)} 个关键帧，评分 {overall:.0f}',
            result=result,
        )
    except Exception as e:
        traceback.print_exc()
        task_store.update(task_id,
            status='error',
            message=str(e),
        )


# ============================================================
# 同步 SSE 流式 API（保留兼容）
# ============================================================

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "models": "pose+hands+physics_v3+daily"})


@app.route('/api/models/frame-perception', methods=['POST'])
def frame_perception():
    """
    前端模型管线 Stage 1: 逐帧感知（异步 SSE 流式）
    输入: 视频文件 (multipart) 或 JSON { videoPath: "..." }
    输出: SSE 流式推送每帧检测结果
    """
    # 获取视频路径
    video_path = None
    if request.is_json:
        data = request.get_json()
        video_path = data.get("videoPath")
    elif 'video' in request.files:
        video_file = request.files['video']
        tmp_path = PROJECT_DIR / "output" / "uploaded_video.mp4"
        video_file.save(str(tmp_path))
        video_path = str(tmp_path)

    if not video_path or not Path(video_path).exists():
        return jsonify({"error": "Video not found"}), 400

    step = max(1, int(request.args.get("step", 5)))

    def generate():
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = 0
        processed = 0
        action_frames = []

        yield f"event: status\ndata: {json.dumps({'step': 'loading', 'message': '模型已加载，开始逐帧检测...', 'progress': 0})}\n\n"

        while True:
            ret, frame = cap.read()
            if not ret: break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            processed += 1
            progress = min(90, int(processed / (total_frames / step) * 90))
            ts_ms = int(frame_idx / fps * 1000)

            frame_result = process_frame(frame, frame_idx, fps)

            # 发送帧级结果
            observations = []
            if frame_result.get("pose"):
                observations.append("person_detected")
            if frame_result.get("hands"):
                observations.append(f"hands:{len(frame_result['hands'])}")
            for obj in frame_result.get("objects", []):
                observations.append(f"object:{obj['class']}({obj['confidence']:.2f})")

            for action in frame_result.get("actions", []):
                action_frames.append({
                    "frameId": frame_result["frameId"],
                    "timestampMs": ts_ms,
                    "actionType": action.get("actionType", "unknown"),
                    "confidence": action.get("confidence", 0.5),
                    "observations": observations,
                })

            # 每 20 帧发送一次进度
            if processed % 20 == 0:
                yield f"event: status\ndata: {json.dumps({'step': 'processing', 'message': f'已检测 {processed} 帧，发现 {len(action_frames)} 个动作', 'progress': progress})}\n\n"

            # 发现问题动作时立即推送
            if frame_result.get("actions"):
                yield f"event: analysis\ndata: {json.dumps({'frameId': frame_result['frameId'], 'timestampMs': ts_ms, 'actions': frame_result['actions'], 'objects': [o['class'] for o in frame_result.get('objects', [])], 'hands': len(frame_result.get('hands', []))})}\n\n"

            frame_idx += 1

        cap.release()

        # 发送完成
        yield f"event: status\ndata: {json.dumps({'step': 'done', 'message': f'检测完成！共 {processed} 帧，发现 {len(action_frames)} 个动作', 'progress': 100})}\n\n"
        yield f"event: result\ndata: {json.dumps({'totalFrames': total_frames, 'processedFrames': processed, 'actionFrames': len(action_frames), 'actions': action_frames, 'videoFps': fps, 'step': step})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return Response(
        stream_with_context(generate()),
        content_type='text/event-stream',
        headers={
            'Cache-Control': 'no-cache, no-transform',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no',
        }
    )


@app.route('/api/models/frame-perception-full', methods=['POST'])
def frame_perception_full():
    """完整版：返回所有帧的详细数据（用于可视化）"""
    try:
        data = request.get_json() if request.is_json else {}
        video_path = data.get("videoPath")

        if not video_path or not Path(video_path).exists():
            return jsonify({"error": "Video not found"}), 400

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, int(data.get("step", 5)))  # 默认跳5帧

        all_frames = []
        frame_idx = 0

        def generate():
            nonlocal frame_idx
            while True:
                ret, frame = cap.read()
                if not ret: break
                if frame_idx % step != 0:
                    frame_idx += 1
                    continue
                fr = process_frame(frame, frame_idx, fps)
                yield json.dumps(fr, ensure_ascii=False) + "\n"
                frame_idx += 1
            cap.release()

        return Response(stream_with_context(generate()),
                        content_type='application/x-ndjson')

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("Physics Lab Skeleton Detection API")
    print("=" * 50)
    print(f"Endpoints:")
    print(f"  GET  http://localhost:5001/api/health")
    print(f"  POST http://localhost:5001/api/models/frame-perception")
    print(f"  POST http://localhost:5001/api/models/frame-perception-full")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5001, debug=False)
