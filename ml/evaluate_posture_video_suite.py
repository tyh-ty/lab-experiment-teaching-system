from __future__ import annotations

import argparse
import csv
import html
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from build_posture_features import feature_vector


POSTURE_CLASSES = ("upright", "operational-bend", "posture-risk")


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Evaluate the browser posture model on a video regression suite."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=workspace / "ml" / "artifacts" / "lab-monitor" / "posture" / "posture-model.json",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=workspace / "projects" / "public" / "models" / "mediapipe" / "pose_landmarker.task",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "ml" / "output" / "lab-monitor" / "posture-test-suite" / "evaluation",
    )
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--visibility-threshold", type=float, default=0.35)
    parser.add_argument("--confidence-threshold", type=float, default=0.7)
    parser.add_argument(
        "--public-report",
        type=Path,
        default=None,
        help="also copy the generated HTML report to a web-served project path",
    )
    return parser.parse_args()


def load_model(path: Path) -> dict[str, object]:
    model = json.loads(path.read_text(encoding="utf-8"))
    if model.get("modelType") != "standardized-mlp-classifier":
        raise ValueError("unsupported posture model type")
    if tuple(item["kind"] for item in model["classes"]) != POSTURE_CLASSES:
        raise ValueError("posture model classes do not match the expected order")
    return model


def model_predict(model: dict[str, object], features: list[float]) -> tuple[str, float, float]:
    normalization = model["normalization"]
    logits = [
        (value - mean) / scale
        for value, mean, scale in zip(
            features, normalization["mean"], normalization["scale"]
        )
    ]
    for layer in model["classifier"]["layers"]:
        output = [
            sum(weight * value for weight, value in zip(row, logits)) + bias
            for row, bias in zip(layer["weights"], layer["bias"])
        ]
        logits = [max(0.0, value) for value in output] if layer["activation"] == "relu" else output
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    total = sum(exponentials)
    probabilities = [value / total for value in exponentials]
    index = int(np.argmax(probabilities))
    return POSTURE_CLASSES[index], probabilities[index], probabilities[2]


def visible(point: object | None, threshold: float) -> bool:
    return bool(
        point
        and math.isfinite(float(point.x))
        and math.isfinite(float(point.y))
        and -0.08 <= float(point.x) <= 1.08
        and -0.08 <= float(point.y) <= 1.08
        and float(point.visibility or 0) >= threshold
    )


def distance(first: object, second: object) -> float:
    return math.hypot(float(first.x) - float(second.x), float(first.y) - float(second.y))


def midpoint(first: object, second: object) -> tuple[float, float, float]:
    return (
        (float(first.x) + float(second.x)) / 2,
        (float(first.y) + float(second.y)) / 2,
        (float(first.z) + float(second.z)) / 2,
    )


def rule_risk(landmarks: list[object], threshold: float) -> bool:
    left_shoulder, right_shoulder = landmarks[11], landmarks[12]
    left_hip, right_hip = landmarks[23], landmarks[24]
    if not all(
        visible(point, threshold)
        for point in (left_shoulder, right_shoulder, left_hip, right_hip)
    ):
        return False
    shoulder = midpoint(left_shoulder, right_shoulder)
    hip = midpoint(left_hip, right_hip)
    shoulder_width = distance(left_shoulder, right_shoulder)
    torso_offset = abs(shoulder[0] - hip[0])
    torso_gap = hip[1] - shoulder[1]
    torso_length = math.hypot(torso_offset, torso_gap)
    if (
        shoulder_width < 0.045
        or shoulder_width > 0.55
        or torso_gap < 0.055
        or torso_length < 0.08
        or torso_length > 0.72
    ):
        return False
    nose = landmarks[0]
    left_ear, right_ear = landmarks[7], landmarks[8]
    if visible(nose, threshold):
        head = (float(nose.x), float(nose.y), float(nose.z))
    elif visible(left_ear, threshold) and visible(right_ear, threshold):
        head = midpoint(left_ear, right_ear)
    else:
        head = None
    lean_angle = math.degrees(math.atan2(torso_offset, max(0.001, torso_gap)))
    compression = torso_gap / shoulder_width
    elevation = (shoulder[1] - head[1]) / torso_length if head else None
    head_offset = abs(head[0] - shoulder[0]) / torso_length if head else None
    forward_depth = (hip[2] - shoulder[2]) / max(0.08, shoulder_width)
    lateral = lean_angle >= 28
    lowered = elevation is not None and elevation <= 0.28
    compressed = compression <= 0.72 and elevation is not None and elevation <= 0.62
    depth = forward_depth >= 0.9 and compression <= 1 and elevation is not None and elevation <= 0.58
    extended = head_offset is not None and head_offset >= 0.62 and lean_angle >= 14
    forward = not lateral and (compressed or depth or extended)
    return lateral or lowered or forward


def stable_count(total: int, confidence_threshold: float) -> int:
    return max(1, math.ceil(total * max(0.2, min(0.5, confidence_threshold * 0.5))))


def binary_metrics(expected: list[bool], predicted: list[bool]) -> dict[str, float | int]:
    expected_array = np.asarray(expected, dtype=bool)
    predicted_array = np.asarray(predicted, dtype=bool)
    tp = int(np.sum(expected_array & predicted_array))
    fp = int(np.sum(~expected_array & predicted_array))
    fn = int(np.sum(expected_array & ~predicted_array))
    tn = int(np.sum(~expected_array & ~predicted_array))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "accuracy": (tp + tn) / max(1, len(expected)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "truePositive": tp,
        "falsePositive": fp,
        "falseNegative": fn,
        "trueNegative": tn,
    }


def evaluate_video(
    record: dict[str, object],
    model: dict[str, object],
    landmarker: object,
    sample_fps: float,
    visibility_threshold: float,
    confidence_threshold: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    path = Path(str(record["video"]))
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open test video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 12.0)
    step = max(1, round(fps / max(0.5, sample_fps)))
    frame_index = 0
    sampled = 0
    pose_frames = 0
    feature_frames = 0
    model_risk: list[bool] = []
    rule_risk_values: list[bool] = []
    frame_rows: list[dict[str, object]] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step != 0:
                frame_index += 1
                continue
            sampled += 1
            timestamp = frame_index / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            if not result.pose_landmarks:
                model_risk.append(False)
                rule_risk_values.append(False)
                frame_rows.append(
                    {
                        "videoId": record["id"],
                        "expectedRisk": bool(record["expectedRisk"]),
                        "frameIndex": frame_index,
                        "timestamp": timestamp,
                        "pose": False,
                        "features": False,
                        "modelClass": "unavailable",
                        "modelConfidence": 0.0,
                        "riskProbability": 0.0,
                        "modelRisk": False,
                        "ruleRisk": False,
                    }
                )
                frame_index += 1
                continue
            pose_frames += 1
            landmarks = list(result.pose_landmarks[0])
            current_rule_risk = rule_risk(landmarks, max(0.3, visibility_threshold))
            features = feature_vector(landmarks, visibility_threshold)
            if features is None:
                model_class, model_confidence, risk_probability = "unavailable", 0.0, 0.0
            else:
                feature_frames += 1
                model_class, model_confidence, risk_probability = model_predict(model, features)
            current_model_risk = risk_probability >= float(model.get("riskConfidence", 0.55))
            model_risk.append(current_model_risk)
            rule_risk_values.append(current_rule_risk)
            frame_rows.append(
                {
                    "videoId": record["id"],
                    "expectedRisk": bool(record["expectedRisk"]),
                    "frameIndex": frame_index,
                    "timestamp": timestamp,
                    "pose": True,
                    "features": features is not None,
                    "modelClass": model_class,
                    "modelConfidence": model_confidence,
                    "riskProbability": risk_probability,
                    "modelRisk": current_model_risk,
                    "ruleRisk": current_rule_risk,
                }
            )
            frame_index += 1
    finally:
        capture.release()
    required = stable_count(sampled, confidence_threshold)
    model_stable = sum(model_risk) >= required
    rule_stable = sum(rule_risk_values) >= required
    fusion_risk = [model or rule for model, rule in zip(model_risk, rule_risk_values)]
    fusion_stable = sum(fusion_risk) >= required
    expected_risk = bool(record["expectedRisk"])
    result = {
        **record,
        "sampledFrames": sampled,
        "poseFrames": pose_frames,
        "featureFrames": feature_frames,
        "modelRiskFrames": sum(model_risk),
        "ruleRiskFrames": sum(rule_risk_values),
        "fusionRiskFrames": sum(fusion_risk),
        "requiredStableFrames": required,
        "modelStableRisk": model_stable,
        "ruleStableRisk": rule_stable,
        "fusionStableRisk": fusion_stable,
        "expectedRisk": expected_risk,
        "modelCorrect": model_stable == expected_risk,
        "ruleCorrect": rule_stable == expected_risk,
        "fusionCorrect": fusion_stable == expected_risk,
        "modelRiskCoverage": sum(model_risk) / max(1, sampled),
        "ruleRiskCoverage": sum(rule_risk_values) / max(1, sampled),
        "fusionRiskCoverage": sum(fusion_risk) / max(1, sampled),
    }
    return result, frame_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_html(path: Path, report: dict[str, object], results: list[dict[str, object]]) -> None:
    rows = []
    for result in results:
        status = "PASS" if result["fusionCorrect"] else "FAIL"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(result['id']))}</td>"
            f"<td>{html.escape(str(result['variantLabel']))}</td>"
            f"<td>{'risk' if result['expectedRisk'] else 'normal'}</td>"
            f"<td>{result['sampledFrames']}</td>"
            f"<td>{result['modelRiskFrames']}/{result['requiredStableFrames']}</td>"
            f"<td>{result['ruleRiskFrames']}/{result['requiredStableFrames']}</td>"
            f"<td>{result['fusionRiskFrames']}/{result['requiredStableFrames']}</td>"
            f"<td class={'pass' if status == 'PASS' else 'fail'}>{status}</td>"
            "</tr>"
        )
    metrics = report["metrics"]
    path.write_text(
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<title>姿态模型自动测试报告</title>"
        "<style>body{font:14px system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;color:#17202a}"
        "table{border-collapse:collapse;width:100%;margin-top:18px}th,td{border:1px solid #d7dde5;padding:8px;text-align:left}"
        "th{background:#f3f6f9}.pass{color:#087f5b;font-weight:700}.fail{color:#c92a2a;font-weight:700}"
        ".metric{display:inline-block;border:1px solid #d7dde5;padding:12px 16px;margin:4px 8px 4px 0;border-radius:6px}</style>"
        f"<h1>姿态模型自动测试报告</h1><p>生成时间：{html.escape(str(report['createdAt']))}</p>"
        f"<p>{html.escape(str(report['warning']))}</p>"
        f"<div class='metric'>融合视频级准确率：{metrics['videoFusion']['accuracy']:.1%}</div>"
        f"<div class='metric'>模型单独视频级准确率：{metrics['videoModelOnly']['accuracy']:.1%}</div>"
        f"<div class='metric'>融合风险帧 F1：{metrics['frameFusion']['f1']:.1%}</div>"
        f"<div class='metric'>规则风险帧 F1：{metrics['frameRule']['f1']:.1%}</div>"
        "<table><thead><tr><th>视频</th><th>变体</th><th>期望</th><th>采样帧</th><th>模型风险帧/稳定门槛</th><th>规则风险帧/稳定门槛</th><th>融合风险帧/稳定门槛</th><th>结果</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></html>\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    model = load_model(args.model.resolve())
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.pose_model.resolve())),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
    )
    results: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = []
    with PoseLandmarker.create_from_options(options) as landmarker:
        for record in manifest["videos"]:
            result, current_frames = evaluate_video(
                record,
                model,
                landmarker,
                args.sample_fps,
                args.visibility_threshold,
                args.confidence_threshold,
            )
            results.append(result)
            frame_rows.extend(current_frames)
    expected_video = [bool(row["expectedRisk"]) for row in results]
    model_video = [bool(row["modelStableRisk"]) for row in results]
    rule_video = [bool(row["ruleStableRisk"]) for row in results]
    fusion_video = [bool(row["fusionStableRisk"]) for row in results]
    expected_frame = [bool(row["expectedRisk"]) for row in frame_rows]
    model_frame = [bool(row["modelRisk"]) for row in frame_rows]
    rule_frame = [bool(row["ruleRisk"]) for row in frame_rows]
    fusion_frame = [model or rule for model, rule in zip(model_frame, rule_frame)]
    report = {
        "schemaVersion": 1,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "task": "posture-video-regression-suite",
        "manifest": str(args.manifest.resolve()),
        "model": str(args.model.resolve()),
        "sampleFps": args.sample_fps,
        "visibilityThreshold": args.visibility_threshold,
        "confidenceThreshold": args.confidence_threshold,
        "stableFramePolicy": "ceil(sampledFrames * clamp(confidenceThreshold * 0.5, 0.2, 0.5))",
        "videoCount": len(results),
        "frameCount": len(frame_rows),
        "metrics": {
            "videoModelOnly": binary_metrics(expected_video, model_video),
            "videoRule": binary_metrics(expected_video, rule_video),
            "videoFusion": binary_metrics(expected_video, fusion_video),
            "frameModelOnly": binary_metrics(expected_frame, model_frame),
            "frameRule": binary_metrics(expected_frame, rule_frame),
            "frameFusion": binary_metrics(expected_frame, fusion_frame),
        },
        "suitePass": all(bool(row["fusionCorrect"]) for row in results),
        "results": results,
        "warning": manifest.get("warning", ""),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "video-results.csv", results)
    write_csv(output_dir / "frame-predictions.csv", frame_rows)
    report_html = output_dir / "report.html"
    write_html(report_html, report, results)
    if args.public_report:
        args.public_report.resolve().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_html, args.public_report.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["suitePass"]:
        raise SystemExit("posture regression suite failed")


if __name__ == "__main__":
    main()
