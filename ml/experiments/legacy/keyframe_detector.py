"""
关键帧识别 —— 轻量化 + 时序平滑
每 N 帧检测一次 → 时序平滑去噪 → 动作变化点 = 关键帧
"""

import time, json, cv2, numpy as np
from pathlib import Path
from collections import deque

# 配置
VIDEO_PATH = "/root/skeleton_project/WeChat_20260723152240.mp4"
MODEL_DIR = Path("/root/skeleton_project")
OUTPUT_DIR = Path("/root/skeleton_project/output")
OUTPUT_DIR.mkdir(exist_ok=True)

SKIP = 5           # 每5帧检测一次
SMOOTH_WINDOW = 5  # 时序平滑窗口：5个检测结果投票
MIN_STEP_DURATION = 1.0  # 最小步骤持续秒数

def load_models():
    from mediapipe.tasks.python import vision as mp_vision, BaseOptions
    from mediapipe.tasks.python.vision.core.image import Image as MPI, ImageFormat as MPIF
    from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
    from ultralytics import YOLO

    po = mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "models" / "pose_landmarker.task")),
        running_mode=VisionTaskRunningMode.IMAGE, num_poses=3,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    pose_lm = mp_vision.PoseLandmarker.create_from_options(po)

    ho = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_DIR / "models" / "hand_landmarker.task")),
        running_mode=VisionTaskRunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    hand_lm = mp_vision.HandLandmarker.create_from_options(ho)

    obj_model = YOLO(str(MODEL_DIR / "physics_detector_v2.pt"))
    print("Models loaded")
    return pose_lm, hand_lm, obj_model


def detect_actions(pose_lm, hand_lm, obj_model, frame_bgr):
    """轻量检测：只返回当前帧的主要动作标签"""
    from mediapipe.tasks.python.vision.core.image import Image as MPI, ImageFormat as MPIF
    h, w = frame_bgr.shape[:2]
    mp_img = MPI(image_format=MPIF.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    pr = pose_lm.detect(mp_img)
    hr = hand_lm.detect(mp_img)
    yr = obj_model(frame_bgr, conf=0.6, verbose=False)

    objects = []
    has_person = pr.pose_landmarks and len(pr.pose_landmarks) > 0
    has_hands = hr.hand_landmarks and len(hr.hand_landmarks) > 0

    for r in yr:
        if r.boxes is None: continue
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < 0.6: continue
            name = obj_model.names.get(int(box.cls[0]), "")
            if name != "person":
                objects.append(name)

    if not has_person:
        return "idle", objects
    if objects:
        return f"holding_{objects[0]}", objects
    if has_hands:
        return "gesturing", objects
    return "observing", objects


def smooth_labels(labels, window=SMOOTH_WINDOW):
    """时序平滑：滑动窗口多数投票"""
    if len(labels) < window:
        return labels
    smoothed = []
    half = window // 2
    for i in range(len(labels)):
        start = max(0, i - half)
        end = min(len(labels), i + half + 1)
        window_labels = [l[0] for l in labels[start:end]]
        # 多数投票
        from collections import Counter
        best_label = Counter(window_labels).most_common(1)[0][0]
        smoothed.append((best_label, labels[i][1], labels[i][2]))
    return smoothed


def extract_keyframes(video_path, skip=SKIP):
    pose_lm, hand_lm, obj_model = load_models()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_name = Path(video_path).stem

    print(f"Video: {total_frames} frames, {fps:.1f} fps, skip={skip}")

    # Step 1: 逐帧检测
    raw_labels = []
    frame_idx = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret: break
        if frame_idx % skip != 0:
            frame_idx += 1
            continue
        ts = frame_idx / fps
        label, objs = detect_actions(pose_lm, hand_lm, obj_model, frame)
        raw_labels.append((label, objs, ts))
        if len(raw_labels) % 40 == 0:
            print(f"  detection: {len(raw_labels)} frames")
        frame_idx += 1
    cap.release()
    print(f"  detection done: {len(raw_labels)} frames in {time.time()-t0:.1f}s")

    # Step 2: 时序平滑
    smoothed = smooth_labels(raw_labels)

    # Step 3: 合并相邻相同标签 = 步骤
    steps = []
    current_label, current_objs, start_ts = smoothed[0]
    for label, objs, ts in smoothed[1:]:
        if label != current_label:
            duration = ts - start_ts
            if duration >= MIN_STEP_DURATION:
                steps.append({
                    "start": round(start_ts, 1),
                    "end": round(ts, 1),
                    "duration": round(duration, 1),
                    "action": current_label,
                    "objects": list(set(current_objs)),
                })
            current_label = label
            current_objs = objs
            start_ts = ts
    # 最后一段
    duration = smoothed[-1][2] - start_ts
    if duration >= MIN_STEP_DURATION:
        steps.append({
            "start": round(start_ts, 1),
            "end": round(smoothed[-1][2], 1),
            "duration": round(duration, 1),
            "action": current_label,
            "objects": list(set(current_objs)),
        })

    # Step 4: 找出关键帧（步骤变化的时刻）
    keyframes = []
    for i, step in enumerate(steps):
        keyframes.append({
            "index": i + 1,
            "time": step["start"],
            "action": step["action"],
            "objects": step["objects"],
            "description": f"步骤{i+1}: {step['action']} ({', '.join(step['objects']) if step['objects'] else '无器材'})",
        })

    return {
        "video": video_name,
        "totalFrames": total_frames,
        "fps": fps,
        "steps": steps,
        "keyframes": keyframes,
        "stepCount": len(steps),
    }


if __name__ == "__main__":
    import sys
    video = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH

    print("=" * 60)
    print("Keyframe Detection (Lightweight + Temporal Smoothing)")
    print("=" * 60)

    result = extract_keyframes(video)
    print(f"\n--- Results: {result['stepCount']} steps ---")
    for kf in result["keyframes"]:
        print(f"  [{kf['time']:6.1f}s] {kf['description']}")

    # Save JSON
    out_path = OUTPUT_DIR / f"keyframes_{result['video']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out_path}")
