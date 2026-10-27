"""Run extraction and candidate inference with their installed Python runtimes."""

from collections.abc import Callable
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
_INFERENCE_LOCK = threading.Lock()


def _run(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=1800,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    if completed.returncode:
        detail = log_path.read_text(encoding="utf-8", errors="replace")[-1800:]
        raise RuntimeError(f"动作识别运行失败，详情见 {log_path.name}：{detail}")


def observe_video(
    video_path: str, work_dir: Path, progress: Callable[[int, str], None]
) -> dict[str, Any]:
    progress(8, "等待动作模型，已保留所选实验步骤")
    with _INFERENCE_LOCK:
        return _observe_video(video_path, work_dir, progress)


def _observe_video(
    video_path: str, work_dir: Path, progress: Callable[[int, str], None]
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    candidate = Path(
        os.environ.get(
            "LAB_ACTION_CANDIDATE",
            str(ROOT / "output/action-context-20261027-v1/candidate"),
        )
    )
    default_runtime = ROOT / (
        ".venv-vla/Scripts/python.exe" if os.name == "nt" else ".venv-vla/bin/python"
    )
    runtime = Path(
        os.environ.get(
            "LAB_ACTION_PYTHON",
            str(default_runtime if default_runtime.is_file() else sys.executable),
        )
    )
    if not (candidate / "config.json").is_file() or not runtime.is_file():
        raise FileNotFoundError(
            "缺少动作候选包或推理 Python，请配置 LAB_ACTION_CANDIDATE / LAB_ACTION_PYTHON"
        )
    script = str(ROOT / "ml/predict_experiment_video.py")
    common = [script, "--work-dir", str(work_dir), "--candidate", str(candidate)]
    progress(10, "提取视频姿态、手部与画面，准备实验步骤证据")
    _run(
        [sys.executable, *common, "--stage", "extract", "--video", str(video_path)],
        work_dir / "extract.log",
    )
    progress(55, "识别视频动作候选，并与所选实验步骤对应")
    _run([str(runtime), *common, "--stage", "predict"], work_dir / "predict.log")
    result = json.loads((work_dir / "observations.json").read_text(encoding="utf-8"))
    progress(95, "已提取动作证据，生成逐步评分表")
    return result
