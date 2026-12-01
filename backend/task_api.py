"""Importable task initialization and legacy endpoints, with injected model workers."""

import logging
from pathlib import Path
import threading
import uuid

from flask import Blueprint, jsonify, request

from analysis_tasks import AnalysisTaskStore
from experiment_evaluation import accuracy_note_for_model


def create_task_store(backend_dir, *, acquire_lock=False):
    store = AnalysisTaskStore(Path(backend_dir) / "output" / "analysis-tasks.sqlite3")
    if acquire_lock:
        store.acquire_instance_lock()
    store.interrupt_incomplete()
    return store


def read_task(store, task_id):
    try:
        task = store.get(task_id)
        result = task.get("result") if task else None
        assessment = result.get("experimentEvaluation") if isinstance(result, dict) else None
        # Old display strings could cite a default specialist after a run had fallen
        # back. Rebuild the response without editing persisted results or reviews.
        if isinstance(assessment, dict) and assessment.get("accuracyNoteVersion") is None:
            assessment["accuracyNote"] = accuracy_note_for_model(
                assessment.get("protocolId"), assessment.get("modelInfo")
            )
            assessment["accuracyNoteVersion"] = 2
        return task
    except (OSError, ValueError):
        logging.exception("Task result is missing or corrupt: %s", task_id)
        return {"status": "error", "progress": 0,
                "message": "结果文件丢失或损坏", "result": None}


ALLOWED_VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi", ".mkv"}


def _parse_positive_step(raw_value, *, default=5):
    if raw_value is None:
        return default
    if isinstance(raw_value, bool):
        raise ValueError("step 必须为正整数")
    try:
        step = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("step 必须为正整数") from exc
    if step < 1:
        raise ValueError("step 必须为正整数")
    return step


def _validate_uploaded_video_path(video_path, upload_root: Path) -> Path:
    if not isinstance(video_path, str) or not video_path.strip():
        raise ValueError("缺少视频路径")
    resolved = Path(video_path).resolve()
    if (
        not resolved.is_relative_to(upload_root)
        or not resolved.is_file()
        or resolved.suffix.lower() not in ALLOWED_VIDEO_SUFFIXES
    ):
        raise ValueError("请选择已上传的视频文件")
    return resolved


def _save_multipart_video(video_file, output_dir: Path) -> Path:
    suffix = Path(video_file.filename or "").suffix.lower()
    if suffix not in ALLOWED_VIDEO_SUFFIXES:
        raise ValueError("不支持的视频文件扩展名")
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = output_dir / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
    try:
        video_file.save(str(tmp_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _run_with_temp_cleanup(runner, temp_path: Path, *args):
    try:
        return runner(*args)
    finally:
        temp_path.unlink(missing_ok=True)


def create_task_blueprint(task_store, output_dir, *, analysis_runner,
                          semantic_runner, generic_runner, map_steps,
                          thread_factory=threading.Thread,
                          upload_root: Path | None = None):
    blueprint = Blueprint("analysis_tasks", __name__)
    output_dir = Path(output_dir)
    resolved_upload_root = (
        Path(upload_root).resolve()
        if upload_root is not None
        else output_dir.parent.resolve()
    )

    @blueprint.route('/api/analyze/async', methods=['POST'])
    def analyze_async():
        """提交视频异步分析，立即返回 taskId"""
        try:
            step = _parse_positive_step(request.args.get("step"), default=5)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        video_path = None
        temp_upload_path: Path | None = None

        if request.is_json:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return jsonify({"error": "请求必须为 JSON 对象"}), 400
            try:
                resolved = _validate_uploaded_video_path(
                    data.get("videoPath"), resolved_upload_root
                )
            except (ValueError, OSError) as exc:
                return jsonify({"error": str(exc)}), 400
            video_path = str(resolved)
        elif 'video' in request.files:
            try:
                temp_upload_path = _save_multipart_video(
                    request.files['video'], output_dir
                )
            except (ValueError, OSError) as exc:
                return jsonify({"error": str(exc)}), 400
            video_path = str(temp_upload_path)
        else:
            return jsonify({"error": "Video not found"}), 400

        task_id = uuid.uuid4().hex[:12]

        try:
            task_store.create(
                task_id, message='任务已提交，等待处理...', video_path=video_path
            )

            # 启动后台线程处理（直传临时文件在任务结束或异常后回收）
            if temp_upload_path is not None:
                thread = thread_factory(
                    target=_run_with_temp_cleanup,
                    args=(analysis_runner, temp_upload_path, task_id, video_path, step),
                    daemon=True,
                )
            else:
                thread = thread_factory(
                    target=analysis_runner,
                    args=(task_id, video_path, step),
                    daemon=True,
                )
            thread.start()
        except Exception:
            if temp_upload_path is not None:
                temp_upload_path.unlink(missing_ok=True)
            raise

        return jsonify({"taskId": task_id, "status": "pending"})

    @blueprint.route('/api/analyze/async/<task_id>', methods=['GET'])
    def analyze_task_status(task_id):
        """查询异步任务状态 / 结果"""
        task = read_task(task_store, task_id)
        if not task:
            return jsonify({"error": "Task not found"}), 404
        return jsonify({
            "taskId": task_id,
            "status": task["status"],
            "progress": task["progress"],
            "message": task.get("message", ""),
            "result": task.get("result"),
        })

    @blueprint.route('/api/analyze/semantic-keyframes', methods=['POST'])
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
        if "step" in request.args:
            try:
                _parse_positive_step(request.args.get("step"))
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400

        video_path = None
        temp_upload_path: Path | None = None
        experiment = None
        custom_steps = None
        key_steps = None
        analysis_config = None

        if request.is_json:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                return jsonify({"error": "请求必须为 JSON 对象"}), 400
            if "step" in data and data["step"] is not None:
                try:
                    _parse_positive_step(data["step"])
                except ValueError as exc:
                    return jsonify({"error": str(exc)}), 400
            raw_exp = data.get("experiment")
            experiment = raw_exp.strip() if isinstance(raw_exp, str) and raw_exp.strip() else None
            custom_steps = data.get("customSteps")
            key_steps = data.get("keySteps")
            analysis_config = data.get("analysisConfig")
            try:
                resolved = _validate_uploaded_video_path(
                    data.get("videoPath"), resolved_upload_root
                )
            except (ValueError, OSError) as exc:
                return jsonify({"error": str(exc)}), 400
            video_path = str(resolved)
        elif 'video' in request.files:
            raw_exp = request.form.get("experiment")
            experiment = raw_exp.strip() if isinstance(raw_exp, str) and raw_exp.strip() else None
            if experiment == "custom":
                return jsonify({"error": "至少需要2个步骤"}), 400
            if experiment not in ("spring", "parallelogram"):
                return jsonify({"error": "未指定有效的实验类型（请提供 experiment 或步骤定义）"}), 400
            try:
                temp_upload_path = _save_multipart_video(
                    request.files['video'], output_dir
                )
            except (ValueError, OSError) as exc:
                return jsonify({"error": str(exc)}), 400
            video_path = str(temp_upload_path)
        else:
            return jsonify({"error": "Video not found"}), 400

        # 关键步骤优先：把 keySteps 自动映射成动作类型后走通用分析器
        try:
            if key_steps:
                custom_steps = map_steps(key_steps)
                experiment = "custom"
            elif custom_steps:
                experiment = "custom"
            if experiment == "custom":
                if not custom_steps or len(custom_steps) < 2:
                    if temp_upload_path is not None:
                        temp_upload_path.unlink(missing_ok=True)
                    return jsonify({"error": "至少需要2个步骤"}), 400
            elif experiment not in ("spring", "parallelogram"):
                if temp_upload_path is not None:
                    temp_upload_path.unlink(missing_ok=True)
                return jsonify({"error": "未指定有效的实验类型或自定义步骤"}), 400

            task_id = uuid.uuid4().hex[:12]
            task_store.create(task_id, message='语义关键帧检测已提交')

            if experiment == "custom":
                runner_fn = generic_runner
                runner_args = (task_id, video_path, custom_steps, analysis_config)
            else:
                runner_fn = semantic_runner
                runner_args = (task_id, video_path, experiment)

            if temp_upload_path is not None:
                thread = thread_factory(
                    target=_run_with_temp_cleanup,
                    args=(runner_fn, temp_upload_path, *runner_args),
                    daemon=True,
                )
            else:
                thread = thread_factory(
                    target=runner_fn,
                    args=runner_args,
                    daemon=True,
                )
            thread.start()
        except Exception:
            if temp_upload_path is not None:
                temp_upload_path.unlink(missing_ok=True)
            raise

        return jsonify({"taskId": task_id, "status": "pending"})

    return blueprint
