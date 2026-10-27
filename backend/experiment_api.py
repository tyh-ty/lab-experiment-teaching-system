"""Experiment-oriented analysis and persisted teacher step reviews."""

from collections.abc import Callable
import logging
from pathlib import Path
import threading
import uuid
from typing import Any

from flask import Blueprint, jsonify, request

from experiment_evaluation import (
    apply_teacher_review,
    build_protocol,
    evaluate_experiment,
)
from analysis_tasks import AnalysisTaskStore


def run_protocol_analysis(
    store: AnalysisTaskStore,
    task_id: str,
    video_path: str,
    protocol: dict[str, Any],
    *,
    observer: Callable | None = None,
    auxiliary_analyzer: Callable | None = None,
) -> None:
    try:
        store.update(
            task_id,
            status="processing",
            message=f"按《{protocol['name']}》生成步骤评价",
            progress=5,
        )
        observed = {
            "observations": [],
            "modelInfo": {"note": "当前动作候选未覆盖此实验，按所选步骤进行教师复核"},
        }
        if protocol["inferenceSupported"]:
            if observer is None:
                from experiment_inference import observe_video

                observer = observe_video
            try:
                observed = observer(
                    video_path,
                    store.db_path.parent / "experiment-inference" / task_id,
                    lambda value, text: store.update(
                        task_id, progress=value, message=text
                    ),
                )
            except Exception as error:
                logging.exception(
                    "Experiment action recognition failed for %s", task_id
                )
                observed = {
                    "observations": [],
                    "modelInfo": {
                        "error": str(error),
                        "note": "动作识别未完成，保留本实验评分表供教师回看，未自动赋分",
                    },
                }
        evaluation = evaluate_experiment(
            protocol, observed["observations"], observed.get("modelInfo")
        )
        result = {
            "experiment": protocol["id"],
            "experimentName": protocol["name"],
            "experimentEvaluation": evaluation,
            "reviewRevision": 0,
            "overallScore": None,
            "steps": evaluation["steps"],
            "keyframes": [],
            "videoPath": video_path,
        }
        if auxiliary_analyzer is not None:
            store.update(
                task_id, progress=96, message="补充表情与安全检测，逐步分数由教师确认"
            )
            # Use only observed step intervals; absent steps have no video time.
            observed_steps = [
                {"name": step["name"], "start": item["start"], "end": item["end"]}
                for step in evaluation["steps"]
                for item in step["evidence"]
            ]
            try:
                result.update(auxiliary_analyzer(video_path, steps=observed_steps))
            except Exception as error:
                logging.exception("Auxiliary analysis failed for %s", task_id)
                result["auxiliaryError"] = str(error)
        store.update(
            task_id,
            status="completed",
            progress=100,
            result=result,
            message="实验步骤评价已生成，请逐步复核评分",
        )
    except Exception as error:
        logging.exception("Experiment evaluation failed for %s", task_id)
        store.update(task_id, status="error", message=str(error))


def create_experiment_blueprint(
    store: AnalysisTaskStore, upload_root: Path, *, runner: Callable | None = None
) -> Blueprint:
    blueprint = Blueprint("experiment_evaluation", __name__)
    upload_root = Path(upload_root).resolve()
    if runner is None:

        def runner(task_id, path, protocol):
            run_protocol_analysis(store, task_id, path, protocol)

    @blueprint.post("/api/analyze/experiment")
    def submit():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="请求必须为 JSON 对象"), 400
        try:
            value = body.get("videoPath")
            if not isinstance(value, str):
                raise ValueError("缺少视频路径")
            video = Path(value).resolve()
            if (
                not video.is_relative_to(upload_root)
                or not video.is_file()
                or video.suffix.lower() not in {".mp4", ".webm", ".mov", ".avi", ".mkv"}
            ):
                raise ValueError("请选择已上传的视频文件")
            protocol = build_protocol(
                body.get("typeId"),
                experiment_name=body.get("experimentName"),
                steps=body.get("customSteps") or body.get("keySteps"),
            )
        except (ValueError, OSError) as error:
            return jsonify(error=str(error)), 400
        task_id = uuid.uuid4().hex
        store.create(
            task_id, video_path=str(video), message=f"已选择实验：{protocol['name']}"
        )
        threading.Thread(
            target=runner, args=(task_id, str(video), protocol), daemon=True
        ).start()
        return jsonify(taskId=task_id, status="pending")

    @blueprint.get("/api/analyze/experiment/<task_id>")
    def status(task_id):
        task = store.get(task_id)
        return (jsonify(task), 200) if task else (jsonify(error="任务不存在"), 404)

    @blueprint.post("/api/analyze/experiment/<task_id>/review")
    def review(task_id):
        task = store.get(task_id)
        if task is None:
            return jsonify(error="任务不存在"), 404
        if task["status"] != "completed" or not isinstance(task.get("result"), dict):
            return jsonify(error="请等待分析任务完成"), 409
        evaluation = task["result"].get("experimentEvaluation")
        if not evaluation:
            return jsonify(error="该历史任务没有逐步评分表，请重新提交视频"), 400
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="评分请求必须为 JSON 对象"), 400
        try:
            updated = apply_teacher_review(evaluation, body.get("steps"))
            revision = store.save_review(
                task_id, updated, expected_revision=body.get("revision")
            )
        except ValueError as error:
            return jsonify(error=str(error)), 409 if "revision" in str(error) else 400
        return jsonify(evaluation=updated, revision=revision)

    return blueprint
