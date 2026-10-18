"""Validated async API for semantic action -> step -> score analysis."""

import threading
import traceback
import uuid
from pathlib import Path

from flask import Blueprint, jsonify, request

from action_recognition import ActionRecognizer, capabilities


def create_action_blueprint(tasks, *, uploads_root=None, recognizer_factory=ActionRecognizer, extra_analysis=None):
    blueprint = Blueprint("action_scoring", __name__)
    upload_directory = (Path(uploads_root) if uploads_root else
                        Path(__file__).resolve().parents[1] / "frontend" / "public" / "uploads").resolve()
    capacity = threading.BoundedSemaphore(1)

    @blueprint.get("/api/actions/capabilities")
    def get_capabilities():
        return jsonify({"experiments": capabilities()})

    def run(task_id, video_path, recognizer):
        try:
            tasks.update(task_id, status="processing", progress=1, message="加载语义动作模型...")
            result = recognizer.analyze_video(video_path, progress=lambda progress, message:
                                             tasks.update(task_id, progress=progress, message=message))
            if extra_analysis:
                tasks.update(task_id, progress=95, message="补充表情与安全分析...")
                try:
                    timed_steps = [step for step in result.get("steps", [])
                                   if step.get("start") is not None and step.get("end") is not None]
                    extra = extra_analysis(str(video_path), steps=timed_steps)
                    for key in ("emotionAnalysis", "safetyAnalysis"):
                        if key in extra:
                            result[key] = extra[key]
                except Exception as error:
                    traceback.print_exc()
                    result.setdefault("warnings", []).append(f"表情或安全分析未完成：{error}")
            tasks.update(task_id, status="completed", progress=100, message="动作、步骤与评分分析完成", result=result)
        except Exception as error:
            traceback.print_exc()
            tasks.update(task_id, status="error", message=str(error))
        finally:
            capacity.release()

    @blueprint.post("/api/analyze/action-steps")
    @blueprint.post("/api/analyze/semantic-keyframes")
    def submit():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("videoPath"), str) or not isinstance(body.get("typeId"), str):
            return jsonify({"error": "请提供 videoPath 与 typeId"}), 400
        try:
            video_path = Path(body["videoPath"]).resolve()
            valid_video = (video_path.is_relative_to(upload_directory) and video_path.is_file()
                           and video_path.suffix.lower() in (".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v"))
        except (ValueError, OSError):
            valid_video = False
        if not valid_video:
            return jsonify({"error": "仅支持上传目录中的有效视频文件"}), 400
        recognizer = recognizer_factory(body["typeId"])
        if not recognizer.supported or body.get("customSteps"):
            return jsonify({"error": "此实验尚无配套的语义动作模型与评分表，暂不能自动评分",
                            "code": "ACTION_MODEL_UNAVAILABLE"}), 422
        expected_steps = [step["name"] for step in recognizer.rubric["steps"]]
        if body.get("keySteps") is not None and body["keySteps"] != expected_steps:
            return jsonify({"error": "实验步骤与模型配套评分表不一致，请刷新页面后重试",
                            "code": "RUBRIC_MISMATCH"}), 422
        if not capacity.acquire(blocking=False):
            return jsonify({"error": "已有视频正在分析，请完成后重试"}), 429
        task_id = uuid.uuid4().hex[:12]
        try:
            tasks.create(task_id, message="动作识别任务已提交", video_path=str(video_path))
            threading.Thread(target=run, args=(task_id, video_path, recognizer), daemon=True).start()
        except Exception:
            capacity.release()
            raise
        return jsonify({"taskId": task_id, "status": "pending"}), 202

    return blueprint
