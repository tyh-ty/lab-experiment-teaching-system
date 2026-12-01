"""Experiment analysis with automatic scoring and optional teacher overrides."""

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
from quality_proxies import enrich_evaluation_with_quality_proxies
from analysis_tasks import AnalysisTaskStore
from task_api import read_task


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
            message=f"按《{protocol['name']}》识别动作并打分",
            progress=5,
        )
        observed = {
            "observations": [],
            "modelInfo": {"note": "自定义实验还没有步骤与动作的对应关系"},
        }
        if protocol["inferenceSupported"]:
            if observer is None:
                from experiment_inference import observer_for

                observer = observer_for(protocol)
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
                        "note": "动作识别未完成，未能自动打分",
                    },
                }
        evaluation = evaluate_experiment(
            protocol,
            observed["observations"],
            observed.get("modelInfo"),
            min_usable_confidence=protocol.get("minUsableConfidence"),
        )
        evaluation = enrich_evaluation_with_quality_proxies(evaluation, video_path)
        result = {
            "experiment": protocol["id"],
            "experimentName": protocol["name"],
            "experimentEvaluation": evaluation,
            "reviewRevision": 0,
            "overallScore": evaluation["overallScore"],
            "steps": evaluation["steps"],
            "keyframes": [],
            "videoPath": video_path,
        }
        if auxiliary_analyzer is not None:
            store.update(
                task_id, progress=96, message="补充表情与安全检测"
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
            message=evaluation["scoringNote"] or "自动打分完成",
        )
        try:
            store.record_shadow_scoring(task_id, evaluation, video_path=video_path)
        except Exception as shadow_err:
            logging.warning("Shadow scoring persistence failed for %s: %s", task_id, shadow_err)
    except Exception as error:
        logging.exception("Experiment evaluation failed for %s", task_id)
        store.record_failure(task_id, str(error))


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
            raw_settings = body.get("settings")
            if raw_settings is not None:
                if not isinstance(raw_settings, dict):
                    raise ValueError("settings 必须为对象")
                raw_conf = raw_settings.get("confidenceThreshold")
                if raw_conf is not None:
                    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                        raise ValueError("confidenceThreshold 必须为数字")
                    conf_val = float(raw_conf)
                    if not (0.10 <= conf_val <= 0.90):
                        raise ValueError("confidenceThreshold 必须介于 0.10 与 0.90 之间")
                    protocol["minUsableConfidence"] = conf_val
        except (ValueError, OSError) as error:
            return jsonify(error=str(error)), 400
        task_id = uuid.uuid4().hex
        store.create(
            task_id,
            video_path=str(video),
            message=f"已选择实验：{protocol['name']}",
            protocol=protocol,
        )
        threading.Thread(
            target=runner, args=(task_id, str(video), protocol), daemon=True
        ).start()
        return jsonify(taskId=task_id, status="pending")

    @blueprint.get("/api/analyze/experiment/<task_id>")
    def status(task_id):
        task = read_task(store, task_id)
        return (jsonify(task), 200) if task else (jsonify(error="任务不存在"), 404)

    @blueprint.post("/api/analyze/experiment/<task_id>/review")
    def review(task_id):
        task = read_task(store, task_id)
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

    @blueprint.get("/api/internal/shadow-scoring/summary")
    def shadow_scoring_summary():
        """Internal QA telemetry summary of silent shadow-scoring logs (not exposed in teacher UI)."""
        return jsonify(store.summarize_shadow_scoring())

    return blueprint


def resume_recoverable_tasks(
    store: AnalysisTaskStore,
    runner: Callable[[str, str, dict[str, Any]], Any],
    *,
    thread_factory: Callable[..., threading.Thread] = threading.Thread,
    max_requeue: int = 1,
) -> list[str]:
    """Requeue and restart interrupted experiment tasks whose video + protocol are intact.

    Respects the per-task max_requeue cap (default 1) to prevent crash-looping poison videos.
    """
    resumed: list[str] = []
    for item in store.find_recoverable_interrupted(max_requeue=max_requeue):
        protocol = item.get("protocol")
        if not isinstance(protocol, dict) or not protocol.get("id"):
            continue
        task_id = item["taskId"]
        video_path = item["videoPath"]
        if not store.requeue_interrupted(task_id, max_requeue=max_requeue):
            continue
        thread_factory(
            target=runner, args=(task_id, video_path, protocol), daemon=True
        ).start()
        resumed.append(task_id)
    return resumed
