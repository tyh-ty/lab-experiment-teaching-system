"""
语义关键帧识别 —— 基于物理实验先验模板
实验：探究弹簧弹力与形变量的关系 (Hooke's Law)

状态机: S1归零 → S2初态 → {S3加载 → S4稳态}* → S5循环
"""

import time, json, cv2, numpy as np
from pathlib import Path
from collections import deque

# ============================================================
# 配置
# ============================================================
VIDEO_PATH = "/root/skeleton_project/WeChat_20260722170040.mp4"
MODEL_DIR = Path("/root/skeleton_project")
OUTPUT_DIR = Path("/root/skeleton_project/output")
OUTPUT_DIR.mkdir(exist_ok=True)

SKIP = 5
SMOOTH_WINDOW = 5
MOTION_THRESHOLD = 0.02  # 光流幅值阈值（像素），低于此值=静止
MOTION_HISTORY = 3       # 连续静止帧数才判定稳态

# ============================================================
# 模型加载
# ============================================================
def load_models():
    from mediapipe.tasks.python import vision as mv, BaseOptions
    from mediapipe.tasks.python.vision.core.image import Image as MI, ImageFormat as MIF
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    from ultralytics import YOLO

    po = mv.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_DIR/"models"/"pose_landmarker.task")),
        running_mode=VisionTaskRunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    pose_lm = mv.PoseLandmarker.create_from_options(po)

    ho = mv.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_DIR/"models"/"hand_landmarker.task")),
        running_mode=VisionTaskRunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    hand_lm = mv.HandLandmarker.create_from_options(ho)

    obj_model = YOLO(str(MODEL_DIR/"physics_detector.pt"))
    print("Models loaded: Pose, Hands, Physics Detector")
    return pose_lm, hand_lm, obj_model


# ============================================================
# 运动检测（光流法）
# ============================================================
class MotionDetector:
    def __init__(self):
        self.prev_gray = None
        self.prev_pts = None
        self.still_counter = 0

    def detect(self, frame_bgr):
        """返回 (is_moving, motion_magnitude)"""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        if self.prev_gray is None:
            self.prev_gray = gray
            # 采样特征点（均匀网格）
            pts = []
            for y in range(0, h, 20):
                for x in range(0, w, 20):
                    pts.append([x, y])
            self.prev_pts = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
            return False, 0.0

        # Lucas-Kanade 光流
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

        if next_pts is None or status is None:
            self.prev_gray = gray
            return False, 0.0

        # 计算运动幅度
        good_new = next_pts[status == 1]
        good_old = self.prev_pts[status == 1]
        if len(good_new) > 0:
            motion = np.mean(np.sqrt(np.sum((good_new - good_old) ** 2, axis=1)))
        else:
            motion = 0.0

        # 更新状态
        self.prev_gray = gray
        self.prev_pts = good_new.reshape(-1, 1, 2)

        # 静止判断
        if motion < MOTION_THRESHOLD:
            self.still_counter += 1
        else:
            self.still_counter = 0

        is_still = self.still_counter >= MOTION_HISTORY
        return not is_still, motion


# ============================================================
# 语义状态机
# ============================================================
class SemanticStateMachine:
    def __init__(self):
        self.state = "S0_INIT"
        self.iteration_count = 0
        self.state_history = []

    def transition(self, has_person, has_hands, objects, is_moving, motion_val):
        """根据观测更新状态，返回 (state_id, action_label)"""
        has_objects = len(objects) > 0

        # 宽松状态转移（适配不同视频质量）
        if self.state == "S0_INIT":
            if has_person or has_objects:
                self.state = "S1_ZEROING"

        elif self.state == "S1_ZEROING":
            # 系统就绪：有人或有物体被检测到 → 进入初态
            if not is_moving and has_objects:
                self.state = "S2_EQUILIBRIUM"
                self.iteration_count = 0

        elif self.state == "S2_EQUILIBRIUM":
            # 初态稳定 → 检测到运动或手部操作 → 进入加载
            if is_moving or has_hands:
                self.state = "S3_LOADING"

        elif self.state == "S3_LOADING":
            # 扰动中 → 运动停止 → 进入稳态
            if not is_moving and not has_hands:
                self.state = "S4_STABLE"
                self.iteration_count += 1

        elif self.state == "S4_STABLE":
            # 稳态 → 又开始运动 → 新一轮加载
            if is_moving or has_hands:
                self.state = "S3_LOADING"

        # 动作标签
        action_map = {
            "S0_INIT": "setup",
            "S1_ZEROING": "zeroing",
            "S2_EQUILIBRIUM": "initial_stable",
            "S3_LOADING": "loading",
            "S4_STABLE": f"stable_reading_iter{self.iteration_count}",
        }
        self.state_history.append((self.state, action_map[self.state]))
        return self.state, action_map[self.state]


# ============================================================
# 帧级感知
# ============================================================
def perceive_frame(pose_lm, hand_lm, obj_model, motion_det, frame_bgr):
    """一帧感知：人物、手部、物体、运动"""
    from mediapipe.tasks.python.vision.core.image import Image as PI, ImageFormat as PIF
    h, w = frame_bgr.shape[:2]
    mp_img = PI(image_format=PIF.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    # Pose
    pr = pose_lm.detect(mp_img)
    has_person = pr.pose_landmarks and len(pr.pose_landmarks) > 0

    # Hands
    hr = hand_lm.detect(mp_img)
    has_hands = hr.hand_landmarks and len(hr.hand_landmarks) > 0

    # Objects
    yr = obj_model(frame_bgr, conf=0.5, verbose=False)
    objects = []
    for r in yr:
        if r.boxes is None: continue
        for box in r.boxes:
            if float(box.conf[0]) > 0.5:
                name = obj_model.names.get(int(box.cls[0]), "")
                if name != "person":
                    objects.append(name)

    # Motion
    is_moving, motion_val = motion_det.detect(frame_bgr)

    return {
        "has_person": has_person,
        "has_hands": has_hands,
        "objects": list(set(objects)),
        "is_moving": is_moving,
        "motion_val": round(float(motion_val), 2),
    }


# ============================================================
# 主流程
# ============================================================
def extract_semantic_keyframes(video_path, skip=SKIP):
    pose_lm, hand_lm, obj_model = load_models()
    motion_det = MotionDetector()
    state_machine = SemanticStateMachine()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = Path(video_path).stem

    print(f"Video: {total_frames} frames, {fps:.1f} fps, RTX 4090")

    raw_frames = []
    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret: break
        if frame_idx % skip != 0:
            frame_idx += 1
            continue

        ts = round(frame_idx / fps, 1)
        obs = perceive_frame(pose_lm, hand_lm, obj_model, motion_det, frame)
        state, action = state_machine.transition(
            obs["has_person"], obs["has_hands"], obs["objects"],
            obs["is_moving"], obs["motion_val"])
        raw_frames.append({"time": ts, "state": state, "action": action, **obs})

        if len(raw_frames) % 60 == 0:
            print(f"  frame {len(raw_frames)} | state={state} | moving={obs['is_moving']} motion={obs['motion_val']:.2f}")

        frame_idx += 1
    cap.release()
    elapsed = time.time() - t0
    print(f"  done: {len(raw_frames)} frames in {elapsed:.1f}s ({elapsed/len(raw_frames)*1000:.0f}ms/frame)")

    # 提取关键帧（状态变化点）
    keyframes = []
    steps = []
    prev_state = None
    step_start = 0
    for i, f in enumerate(raw_frames):
        if f["state"] != prev_state:
            if prev_state is not None:
                step_end = f["time"]
                keyframes.append({
                    "index": len(keyframes) + 1,
                    "time": step_start,
                    "end_time": step_end,
                    "duration": round(step_end - step_start, 1),
                    "state": prev_state,
                    "action": raw_frames[i-1]["action"],
                    "has_hands": raw_frames[i-1]["has_hands"],
                    "is_moving": raw_frames[i-1]["is_moving"],
                    "objects": raw_frames[i-1]["objects"],
                })
            prev_state = f["state"]
            step_start = f["time"]

    # 最后一段
    if prev_state:
        keyframes.append({
            "index": len(keyframes) + 1,
            "time": step_start,
            "end_time": raw_frames[-1]["time"],
            "duration": round(raw_frames[-1]["time"] - step_start, 1),
            "state": prev_state,
            "action": raw_frames[-1]["action"],
            "has_hands": raw_frames[-1]["has_hands"],
            "is_moving": raw_frames[-1]["is_moving"],
            "objects": raw_frames[-1]["objects"],
        })

    # 状态转换步骤
    step_labels = {
        "S0_INIT": "实验准备",
        "S1_ZEROING": "安装与归零",
        "S2_EQUILIBRIUM": "初态稳定（底码挂载）",
        "S3_LOADING": "加载扰动（叠加槽码）",
        "S4_STABLE": f"稳态测量（读数确认）",
    }

    for kf in keyframes:
        kf["label"] = step_labels.get(kf["state"], kf["state"])
        if "iter" in kf["state"]:
            kf["label"] = f"稳态测量 第{kf['state'].split('iter')[-1]}次"

    result = {
        "experiment": "探究弹簧弹力与形变量的关系",
        "video": video_name,
        "totalFrames": total_frames,
        "fps": fps,
        "keyframes": keyframes,
        "keyframeCount": len(keyframes),
    }

    # 打印摘要
    print(f"\n{'='*60}")
    print(f"语义关键帧: {len(keyframes)} 个")
    print(f"{'='*60}")
    for kf in keyframes:
        motion_icon = "~" if kf["is_moving"] else "-"
        hand_icon = "+" if kf["has_hands"] else "."
        objs = ", ".join(kf["objects"][:3]) if kf["objects"] else "无"
        print(f"  [{kf['time']:6.1f}s] {motion_icon}{hand_icon} {kf['state']:20s} | {kf['label']:20s} | {objs}")

    return result


if __name__ == "__main__":
    import sys
    video = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH

    print("=" * 60)
    print("Semantic Keyframe Detection (Spring Experiment)")
    print("=" * 60)

    result = extract_semantic_keyframes(video)

    out_path = OUTPUT_DIR / f"semantic_keyframes_{result['video']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
