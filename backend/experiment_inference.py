"""Run the universal action model in its installed Torch runtime."""

from collections.abc import Callable
from functools import partial
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
_INFERENCE_LOCK = threading.Lock()
INFERENCE_TIMEOUT_SECONDS = 1800
# The background-removed branch roughly doubles the work (measured 76 s -> 174 s on a 199 s video).
PENDULUM_FUSION_TIMEOUT_SECONDS = 3600
PENDULUM_EXPERIMENT = "mechanics"
# Round-5 pendulum model: "fusion" (round 5 + 25 % background-removed branch), "round5", or "legacy" (v3 + DINOv2).
DEFAULT_PENDULUM_MODEL = "fusion"
PENDULUM_MODELS = ("fusion", "round5", "legacy")

ELECTRICITY_EXPERIMENT = "electricity"
ELECTRICITY_SPECIALIST_DIR = ROOT / "backend/models/electricity-real33-b3d400-joint"
DEFAULT_ELECTRICITY_MODEL = "universal"
ELECTRICITY_MODELS = ("universal", "real33_joint_w20")
_ELECTRICITY_MODEL_ALIASES = {
    "": "universal",
    "universal": "universal",
    "off": "universal",
    "0": "universal",
    "false": "universal",
    "real33_joint_w20": "real33_joint_w20",
    "specialist": "real33_joint_w20",
    "on": "real33_joint_w20",
    "1": "real33_joint_w20",
    "true": "real33_joint_w20",
}


_ENABLE_TRUTHY = {"1", "true", "on", "yes"}


def resolve_specialists_enabled(configured: str | None = None) -> bool:
    raw = (
        os.environ.get("LAB_ENABLE_SPECIALISTS", "")
        if configured is None
        else configured
    ).strip().lower()
    return raw in _ENABLE_TRUTHY


def _resolve_specialist_flag(
    env_name: str,
    aliases: dict[str, str],
    valid_models: tuple[str, ...],
    default_model: str,
    enabled_model: str,
    configured: str | None = None,
) -> str:
    """Priority: explicit per-specialist config -> LAB_ENABLE_SPECIALISTS master switch -> universal."""
    raw = (
        os.environ.get(env_name, "")
        if configured is None
        else configured
    ).strip().lower()
    if raw:
        if raw in aliases:
            return aliases[raw]
        logging.warning(
            "%s=%r is not one of %s; using %s",
            env_name,
            raw,
            ", ".join(valid_models),
            default_model,
        )
        return default_model
    if configured is None and resolve_specialists_enabled():
        return enabled_model
    return default_model


def resolve_electricity_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_ELECTRICITY_MODEL",
        _ELECTRICITY_MODEL_ALIASES,
        ELECTRICITY_MODELS,
        DEFAULT_ELECTRICITY_MODEL,
        "real33_joint_w20",
        configured=configured,
    )


_ELECTRICITY_REQUIRED_FILES = (
    "universal-v3/config.json",
    *(f"universal-v3/member-{i}.safetensors" for i in range(5)),
    *(f"universal-v3/member-{i}-normalization.npz" for i in range(5)),
    "dino-candidate/config.json",
    *(f"dino-candidate/dino-member-{i}.safetensors" for i in range(5)),
    *(f"dino-candidate/dino-member-{i}-normalization.npz" for i in range(5)),
    *(f"dino-candidate/dinohand-member-{i}.safetensors" for i in range(5)),
    *(f"dino-candidate/dinohand-member-{i}-normalization.npz" for i in range(5)),
    "mstcn2-dino-hand-rgb/config.json",
    *(f"mstcn2-dino-hand-rgb/member-{i}.safetensors" for i in range(5)),
    *(f"mstcn2-dino-hand-rgb/member-{i}-normalization.npz" for i in range(5)),
)


def electricity_specialist_available(specialist_dir: Path = ELECTRICITY_SPECIALIST_DIR) -> bool:
    return all((specialist_dir / rel).is_file() for rel in _ELECTRICITY_REQUIRED_FILES)


PHYSICS_FORCE_EXPERIMENTS = ("parallelogram", "hooke_spring")
PHYSICS_FORCE_SPECIALIST_DIR = ROOT / "backend/models/physics-force-specialist"
PHYSICS_FORCE_V5_DIR = ROOT / "backend/models/physics-force-v5-wave5"
DEFAULT_PHYSICS_FORCE_MODEL = "universal"
PHYSICS_FORCE_MODELS = ("universal", "wave3c_heads", "wave5_v5")
_PHYSICS_FORCE_MODEL_ALIASES = {
    "": "universal",
    "universal": "universal",
    "off": "universal",
    "0": "universal",
    "false": "universal",
    "wave3c_heads": "wave3c_heads",
    "wave1_heads": "wave3c_heads",
    "specialist": "wave3c_heads",
    "on": "wave3c_heads",
    "1": "wave3c_heads",
    "true": "wave3c_heads",
    "wave5_v5": "wave5_v5",
    "force_v5": "wave5_v5",
    "wave5": "wave5_v5",
    "v5": "wave5_v5",
}
_PHYSICS_FORCE_REQUIRED_FILES = (
    "universal-v3/config.json",
    *(f"universal-v3/member-{i}.safetensors" for i in range(5)),
    *(f"universal-v3/member-{i}-normalization.npz" for i in range(5)),
    "dino-candidate/config.json",
    *(f"dino-candidate/dino-member-{i}.safetensors" for i in range(5)),
    *(f"dino-candidate/dino-member-{i}-normalization.npz" for i in range(5)),
    *(f"dino-candidate/dinohand-member-{i}.safetensors" for i in range(5)),
    *(f"dino-candidate/dinohand-member-{i}-normalization.npz" for i in range(5)),
)


def resolve_physics_force_model(
    configured: str | None = None,
    *,
    experiment_id: str | None = None,
) -> str:
    """Resolve physics-force specialist with optional exact-ID override for hooke_spring.

    Priority for hooke_spring: LAB_HOOKE_SPRING_MODEL -> LAB_PHYSICS_FORCE_MODEL -> universal
    (LAB_ENABLE_SPECIALISTS enables parallelogram automatically, while keeping hooke_spring
    on universal unless explicitly opted in via LAB_HOOKE_SPRING_MODEL or LAB_PHYSICS_FORCE_MODEL).
    """
    if experiment_id == "hooke_spring" and configured is None:
        hooke_raw = os.environ.get("LAB_HOOKE_SPRING_MODEL", "").strip().lower()
        if hooke_raw:
            if hooke_raw in _PHYSICS_FORCE_MODEL_ALIASES:
                return _PHYSICS_FORCE_MODEL_ALIASES[hooke_raw]
            logging.warning(
                "LAB_HOOKE_SPRING_MODEL=%r is not one of %s; using %s",
                hooke_raw,
                ", ".join(PHYSICS_FORCE_MODELS),
                DEFAULT_PHYSICS_FORCE_MODEL,
            )
            return DEFAULT_PHYSICS_FORCE_MODEL
        pf_raw = os.environ.get("LAB_PHYSICS_FORCE_MODEL", "").strip().lower()
        if pf_raw:
            if pf_raw in _PHYSICS_FORCE_MODEL_ALIASES:
                return _PHYSICS_FORCE_MODEL_ALIASES[pf_raw]
            logging.warning(
                "LAB_PHYSICS_FORCE_MODEL=%r is not one of %s; using %s",
                pf_raw,
                ", ".join(PHYSICS_FORCE_MODELS),
                DEFAULT_PHYSICS_FORCE_MODEL,
            )
            return DEFAULT_PHYSICS_FORCE_MODEL
        return DEFAULT_PHYSICS_FORCE_MODEL
    return _resolve_specialist_flag(
        "LAB_PHYSICS_FORCE_MODEL",
        _PHYSICS_FORCE_MODEL_ALIASES,
        PHYSICS_FORCE_MODELS,
        DEFAULT_PHYSICS_FORCE_MODEL,
        "wave3c_heads",
        configured=configured,
    )


def physics_force_specialist_available(specialist_dir: Path = PHYSICS_FORCE_SPECIALIST_DIR) -> bool:
    return all((specialist_dir / rel).is_file() for rel in _PHYSICS_FORCE_REQUIRED_FILES)


def physics_force_v5_available(model_dir: Path = PHYSICS_FORCE_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


WETLAB_EXPERIMENTS = ("dna", "thermodynamics", "titration")
WETLAB_SPECIALIST_DIR = ROOT / "backend/models/wetlab-specialist"
WETLAB_V5_DIR = ROOT / "backend/models/wetlab-v5-wave4"
DEFAULT_WETLAB_MODEL = "universal"
WETLAB_MODELS = ("universal", "wave2_heads", "wave4_v5")
_WETLAB_MODEL_ALIASES = {
    "": "universal",
    "universal": "universal",
    "off": "universal",
    "0": "universal",
    "false": "universal",
    "wave2_heads": "wave2_heads",
    "specialist": "wave2_heads",
    "on": "wave2_heads",
    "1": "wave2_heads",
    "true": "wave2_heads",
    "wave4_v5": "wave4_v5",
    "wetlab_v5": "wave4_v5",
    "wave4": "wave4_v5",
    "v5": "wave4_v5",
}


def resolve_wetlab_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_WETLAB_MODEL",
        _WETLAB_MODEL_ALIASES,
        WETLAB_MODELS,
        DEFAULT_WETLAB_MODEL,
        "wave2_heads",
        configured=configured,
    )


def wetlab_specialist_available(specialist_dir: Path = WETLAB_SPECIALIST_DIR) -> bool:
    return all((specialist_dir / rel).is_file() for rel in _PHYSICS_FORCE_REQUIRED_FILES)


def wetlab_v5_available(model_dir: Path = WETLAB_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


MICROSCOPE_EXPERIMENT = "microscope"
MICROSCOPE_SPECIALIST_DIR = ROOT / "backend/models/microscope-specialist"
MICROSCOPE_V5_DIR = ROOT / "backend/models/microscope-v5-wave5"
DEFAULT_MICROSCOPE_MODEL = "universal"
MICROSCOPE_MODELS = ("universal", "wave3_heads", "wave5_v5")
_MICROSCOPE_MODEL_ALIASES = {
    "": "universal",
    "universal": "universal",
    "off": "universal",
    "0": "universal",
    "false": "universal",
    "wave3_heads": "wave3_heads",
    "specialist": "wave3_heads",
    "on": "wave3_heads",
    "1": "wave3_heads",
    "true": "wave3_heads",
    "wave5_v5": "wave5_v5",
    "microscope_v5": "wave5_v5",
    "wave5": "wave5_v5",
    "v5": "wave5_v5",
}


def resolve_microscope_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_MICROSCOPE_MODEL",
        _MICROSCOPE_MODEL_ALIASES,
        MICROSCOPE_MODELS,
        DEFAULT_MICROSCOPE_MODEL,
        "wave3_heads",
        configured=configured,
    )


def microscope_specialist_available(specialist_dir: Path = MICROSCOPE_SPECIALIST_DIR) -> bool:
    return all((specialist_dir / rel).is_file() for rel in _PHYSICS_FORCE_REQUIRED_FILES)


def microscope_v5_available(model_dir: Path = MICROSCOPE_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


OPTICS_EXPERIMENT = "optics"
OPTICS_V5_DIR = ROOT / "backend/models/optics-v5-wave6"
DEFAULT_OPTICS_MODEL = "universal"
OPTICS_MODELS = ("universal", "wave6_v5")
_OPTICS_MODEL_ALIASES = {
    "": "universal", "universal": "universal", "off": "universal", "0": "universal", "false": "universal",
    "wave6_v5": "wave6_v5", "optics_v5": "wave6_v5", "wave6": "wave6_v5", "v5": "wave6_v5", "on": "wave6_v5", "1": "wave6_v5", "true": "wave6_v5",
}


def resolve_optics_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_OPTICS_MODEL", _OPTICS_MODEL_ALIASES, OPTICS_MODELS, DEFAULT_OPTICS_MODEL, "universal", configured=configured
    )


def optics_v5_available(model_dir: Path = OPTICS_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


CHEM_EXPERIMENTS = ("redox", "organic", "precipitation")
CHEM_V5_DIR = ROOT / "backend/models/chem-v5-wave7"
DEFAULT_CHEM_MODEL = "universal"
CHEM_MODELS = ("universal", "wave7_v5")
_CHEM_MODEL_ALIASES = {
    "": "universal", "universal": "universal", "off": "universal", "0": "universal", "false": "universal",
    "wave7_v5": "wave7_v5", "chem_v5": "wave7_v5", "wave7": "wave7_v5", "v5": "wave7_v5", "on": "wave7_v5", "1": "wave7_v5", "true": "wave7_v5",
}


def resolve_chem_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_CHEM_MODEL", _CHEM_MODEL_ALIASES, CHEM_MODELS, DEFAULT_CHEM_MODEL, "universal", configured=configured
    )


def chem_v5_available(model_dir: Path = CHEM_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


BIO_EXPERIMENTS = ("enzyme", "cell")
BIO_V5_DIR = ROOT / "backend/models/bio-v5-wave7"
DEFAULT_BIO_MODEL = "universal"
BIO_MODELS = ("universal", "wave7_v5")
_BIO_MODEL_ALIASES = {
    "": "universal", "universal": "universal", "off": "universal", "0": "universal", "false": "universal",
    "wave7_v5": "wave7_v5", "bio_v5": "wave7_v5", "wave7": "wave7_v5", "v5": "wave7_v5", "on": "wave7_v5", "1": "wave7_v5", "true": "wave7_v5",
}


def resolve_bio_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_BIO_MODEL", _BIO_MODEL_ALIASES, BIO_MODELS, DEFAULT_BIO_MODEL, "universal", configured=configured
    )


def bio_v5_available(model_dir: Path = BIO_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


UNIVERSAL_V4_EXPERIMENTS = (
    "parallelogram",
    "hooke_spring",
    "microscope",
    "titration",
    "dna",
    "organic",
    "redox",
    "precipitation",
)
UNIVERSAL_V4_DIR = ROOT / "backend/models/universal-v4"
DEFAULT_UNIVERSAL_V4_MODEL = "off"
UNIVERSAL_V4_MODELS = ("off", "v4_2")
_UNIVERSAL_V4_MODEL_ALIASES = {
    "": "off",
    "off": "off",
    "universal": "off",
    "0": "off",
    "false": "off",
    "v4_2": "v4_2",
    "v4": "v4_2",
    "universal_v4": "v4_2",
    "on": "v4_2",
    "1": "v4_2",
    "true": "v4_2",
}
_UNIVERSAL_V4_REQUIRED_FILES = (
    "config.json",
    "norm.npz",
    *(f"member-{i}.pt" for i in range(5)),
)


def resolve_universal_v4_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_UNIVERSAL_V4_MODEL",
        _UNIVERSAL_V4_MODEL_ALIASES,
        UNIVERSAL_V4_MODELS,
        DEFAULT_UNIVERSAL_V4_MODEL,
        "v4_2",
        configured=configured,
    )


def universal_v4_available(model_dir: Path = UNIVERSAL_V4_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


UNIVERSAL_V5_EXPERIMENTS = (
    "parallelogram",
    "hooke_spring",
    "microscope",
    "titration",
    "dna",
    "organic",
    "redox",
    "precipitation",
    "enzyme",
    "cell",
    "chromatography",
)
UNIVERSAL_V5_ALL_EXPERIMENTS = (
    "parallelogram",
    "hooke_spring",
    "mechanics",
    "electricity",
    "optics",
    "thermodynamics",
    "alum_preparation",
    "chromatography",
    "titration",
    "redox",
    "precipitation",
    "organic",
    "hydra_acid",
    "hydra_anesthesia",
    "planaria_cutting",
    "microscope",
    "dna",
    "cell",
    "enzyme",
)
UNIVERSAL_V5_DIR = ROOT / "backend/models/universal-v5"
DEFAULT_UNIVERSAL_V5_MODEL = "off"
UNIVERSAL_V5_MODELS = ("off", "v5_vjepa2", "all")
_UNIVERSAL_V5_MODEL_ALIASES = {
    "": "off",
    "off": "off",
    "universal": "off",
    "0": "off",
    "false": "off",
    "v5_vjepa2": "v5_vjepa2",
    "v5": "v5_vjepa2",
    "universal_v5": "v5_vjepa2",
    "on": "v5_vjepa2",
    "1": "v5_vjepa2",
    "true": "v5_vjepa2",
    "all": "all",
    "all19": "all",
    "unified": "all",
}


def resolve_universal_v5_model(configured: str | None = None) -> str:
    return _resolve_specialist_flag(
        "LAB_UNIVERSAL_V5_MODEL",
        _UNIVERSAL_V5_MODEL_ALIASES,
        UNIVERSAL_V5_MODELS,
        DEFAULT_UNIVERSAL_V5_MODEL,
        "v5_vjepa2",
        configured=configured,
    )


def universal_v5_available(model_dir: Path = UNIVERSAL_V5_DIR) -> bool:
    return all((model_dir / rel).is_file() for rel in _UNIVERSAL_V4_REQUIRED_FILES)


def build_inference_command(
    runtime: Path,
    allowed: list[str],
    video_path: str,
    work_dir: Path,
    *,
    pendulum_model: str | None = None,
    step_alignment: bool = False,
    electricity_model: str | None = None,
    electricity_specialist_dir: Path = ELECTRICITY_SPECIALIST_DIR,
    physics_force_model: str | None = None,
    physics_force_experiment: str | None = None,
    physics_force_specialist_dir: Path = PHYSICS_FORCE_SPECIALIST_DIR,
    physics_force_v5_dir: Path = PHYSICS_FORCE_V5_DIR,
    wetlab_model: str | None = None,
    wetlab_experiment: str | None = None,
    wetlab_specialist_dir: Path = WETLAB_SPECIALIST_DIR,
    wetlab_v5_dir: Path = WETLAB_V5_DIR,
    microscope_model: str | None = None,
    microscope_specialist_dir: Path = MICROSCOPE_SPECIALIST_DIR,
    microscope_v5_dir: Path = MICROSCOPE_V5_DIR,
    optics_model: str | None = None,
    optics_v5_dir: Path = OPTICS_V5_DIR,
    chem_model: str | None = None,
    chem_experiment: str | None = None,
    chem_v5_dir: Path = CHEM_V5_DIR,
    bio_model: str | None = None,
    bio_experiment: str | None = None,
    bio_v5_dir: Path = BIO_V5_DIR,
    universal_v4_model: str | None = None,
    universal_v4_experiment: str | None = None,
    universal_v4_dir: Path = UNIVERSAL_V4_DIR,
    universal_v5_model: str | None = None,
    universal_v5_experiment: str | None = None,
    universal_v5_dir: Path = UNIVERSAL_V5_DIR,
) -> tuple[list[str], int, str]:
    command = [
        str(runtime),
        str(ROOT / "ml/predict_universal_video.py"),
        "--video",
        str(video_path),
        "--work-dir",
        str(work_dir),
        "--allowed",
        ",".join(allowed),
    ]
    timeout = INFERENCE_TIMEOUT_SECONDS
    message = "通用模型正在识别视频动作"
    if pendulum_model:
        command += ["--pendulum-model", pendulum_model]
        if pendulum_model != "legacy":
            message = "单摆专用模型正在识别视频动作"
            if step_alignment:
                command.append("--step-alignment")
        if pendulum_model == "fusion":
            timeout = PENDULUM_FUSION_TIMEOUT_SECONDS
            message = "单摆专用模型正在识别视频动作（含去背景，耗时约为视频时长的 0.9 倍）"
    elif electricity_model == "real33_joint_w20":
        if electricity_specialist_available(electricity_specialist_dir):
            command += [
                "--model-dir",
                str(electricity_specialist_dir / "universal-v3"),
                "--dino-candidate-dir",
                str(electricity_specialist_dir / "dino-candidate"),
                "--mstcn2-model-dir",
                str(electricity_specialist_dir / "mstcn2-dino-hand-rgb"),
                "--action-model",
                "v3_dino_mstcn2",
                "--blend-weight",
                "0.58",
                "--blend-temperature",
                "0.9",
                "--no-redox-bg-adaptive",
                "--mstcn2-blend-weight",
                "0.20",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                ELECTRICITY_EXPERIMENT,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "电学专用模型正在识别视频动作"
        else:
            logging.warning(
                "Electricity specialist dir %s incomplete; falling back to universal model",
                electricity_specialist_dir,
            )
    elif physics_force_model == "wave5_v5" and physics_force_experiment in PHYSICS_FORCE_EXPERIMENTS:
        if physics_force_v5_available(physics_force_v5_dir):
            command += [
                "--action-model",
                "universal_v5",
                "--universal-v5-dir",
                str(physics_force_v5_dir),
                "--blend-temperature",
                "0.9",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                physics_force_experiment,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "力学专项模型 v5（Wave 5 扩采增强，含 V-JEPA 2）正在识别视频动作"
        else:
            logging.warning(
                "Physics-force v5 dir %s incomplete; falling back to universal model",
                physics_force_v5_dir,
            )
    elif physics_force_model == "wave3c_heads" and physics_force_experiment in PHYSICS_FORCE_EXPERIMENTS:
        if physics_force_specialist_available(physics_force_specialist_dir):
            command += [
                "--model-dir",
                str(physics_force_specialist_dir / "universal-v3"),
                "--dino-candidate-dir",
                str(physics_force_specialist_dir / "dino-candidate"),
                "--action-model",
                "v3_dino_blend",
                "--blend-weight",
                "0.58",
                "--blend-temperature",
                "0.9",
                "--no-redox-bg-adaptive",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                physics_force_experiment,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "力学专用模型正在识别视频动作"
        else:
            logging.warning(
                "Physics-force specialist dir %s incomplete; falling back to universal model",
                physics_force_specialist_dir,
            )
    elif wetlab_model == "wave4_v5" and wetlab_experiment in WETLAB_EXPERIMENTS:
        if wetlab_v5_available(wetlab_v5_dir):
            command += [
                "--action-model",
                "universal_v5",
                "--universal-v5-dir",
                str(wetlab_v5_dir),
                "--blend-temperature",
                "0.9",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                wetlab_experiment,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "湿实验专项模型 v5（Wave 4 扩采增强，含 V-JEPA 2）正在识别视频动作"
        else:
            logging.warning(
                "Wet-lab v5 dir %s incomplete; falling back to universal model",
                wetlab_v5_dir,
            )
    elif wetlab_model == "wave2_heads" and wetlab_experiment in WETLAB_EXPERIMENTS:
        if wetlab_specialist_available(wetlab_specialist_dir):
            command += [
                "--model-dir",
                str(wetlab_specialist_dir / "universal-v3"),
                "--dino-candidate-dir",
                str(wetlab_specialist_dir / "dino-candidate"),
                "--action-model",
                "v3_dino_blend",
                "--blend-weight",
                "0.58",
                "--blend-temperature",
                "0.9",
                "--no-redox-bg-adaptive",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                wetlab_experiment,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "湿实验专用模型正在识别视频动作"
        else:
            logging.warning(
                "Wet-lab specialist dir %s incomplete; falling back to universal model",
                wetlab_specialist_dir,
            )
    elif optics_model == "wave6_v5":
        if optics_v5_available(optics_v5_dir):
            command += [
                "--action-model", "universal_v5", "--universal-v5-dir", str(optics_v5_dir),
                "--blend-temperature", "0.9", "--temporal-decoder", "viterbi",
                "--experiment", OPTICS_EXPERIMENT, "--viterbi-stay-bonus", "2.0", "--viterbi-order-penalty", "1.0",
            ]
            message = "光学专项模型 v5（Wave 6 实拍 + 200 仿真，含 V-JEPA 2）正在识别视频动作"
        else:
            logging.warning("Optics v5 dir %s incomplete; falling back to universal model", optics_v5_dir)
    elif chem_model == "wave7_v5" and chem_experiment in CHEM_EXPERIMENTS:
        if chem_v5_available(chem_v5_dir):
            command += [
                "--action-model", "universal_v5", "--universal-v5-dir", str(chem_v5_dir),
                "--blend-temperature", "0.9", "--temporal-decoder", "viterbi",
                "--experiment", chem_experiment, "--viterbi-stay-bonus", "2.0", "--viterbi-order-penalty", "1.0",
            ]
            message = "化学专项模型 v5（Wave 7 扩采增强，含 V-JEPA 2）正在识别视频动作"
        else:
            logging.warning("Chem v5 dir %s incomplete; falling back to universal model", chem_v5_dir)
    elif bio_model == "wave7_v5" and bio_experiment in BIO_EXPERIMENTS:
        if bio_v5_available(bio_v5_dir):
            command += [
                "--action-model", "universal_v5", "--universal-v5-dir", str(bio_v5_dir),
                "--blend-temperature", "0.9", "--temporal-decoder", "viterbi",
                "--experiment", bio_experiment, "--viterbi-stay-bonus", "2.0", "--viterbi-order-penalty", "1.0",
            ]
            message = "生物专项模型 v5（Wave 7 扩采增强，含 V-JEPA 2）正在识别视频动作"
        else:
            logging.warning("Bio v5 dir %s incomplete; falling back to universal model", bio_v5_dir)
    elif microscope_model == "wave5_v5":
        if microscope_v5_available(microscope_v5_dir):
            command += [
                "--action-model",
                "universal_v5",
                "--universal-v5-dir",
                str(microscope_v5_dir),
                "--blend-temperature",
                "0.9",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                MICROSCOPE_EXPERIMENT,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "显微镜专项模型 v5（Wave 5 扩采增强，含 V-JEPA 2）正在识别视频动作"
        else:
            logging.warning(
                "Microscope v5 dir %s incomplete; falling back to universal model",
                microscope_v5_dir,
            )
    elif microscope_model == "wave3_heads":
        if microscope_specialist_available(microscope_specialist_dir):
            command += [
                "--model-dir",
                str(microscope_specialist_dir / "universal-v3"),
                "--dino-candidate-dir",
                str(microscope_specialist_dir / "dino-candidate"),
                "--action-model",
                "v3_dino_blend",
                "--blend-weight",
                "0.58",
                "--blend-temperature",
                "0.9",
                "--no-redox-bg-adaptive",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                MICROSCOPE_EXPERIMENT,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "显微镜专用模型正在识别视频动作"
        else:
            logging.warning(
                "Microscope specialist dir %s incomplete; falling back to universal model",
                microscope_specialist_dir,
            )
    elif universal_v4_model == "v4_2" and universal_v4_experiment:
        if universal_v4_available(universal_v4_dir):
            command += [
                "--action-model",
                "universal_v4",
                "--universal-v4-dir",
                str(universal_v4_dir),
                "--blend-temperature",
                "0.9",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                universal_v4_experiment,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "统一动作模型 v4 正在识别视频动作"
        else:
            logging.warning(
                "Universal v4 dir %s incomplete; falling back to universal model",
                universal_v4_dir,
            )
    elif universal_v5_model in ("v5_vjepa2", "all") and universal_v5_experiment:
        if universal_v5_available(universal_v5_dir):
            command += [
                "--action-model",
                "universal_v5",
                "--universal-v5-dir",
                str(universal_v5_dir),
                "--blend-temperature",
                "0.9",
                "--temporal-decoder",
                "viterbi",
                "--experiment",
                universal_v5_experiment,
                "--viterbi-stay-bonus",
                "2.0",
                "--viterbi-order-penalty",
                "1.0",
            ]
            message = "统一动作模型 v5（含 V-JEPA 2 运动感知）正在识别视频动作"
        else:
            logging.warning(
                "Universal v5 dir %s incomplete; falling back to universal model",
                universal_v5_dir,
            )
    return command, timeout, message


def _run(command: list[str], log_path: Path, timeout: int = INFERENCE_TIMEOUT_SECONDS) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    if completed.returncode:
        detail = log_path.read_text(encoding="utf-8", errors="replace")[-1800:]
        raise RuntimeError(f"动作识别运行失败，详情见 {log_path.name}：{detail}")


def observe_universal_video(
    allowed: list[str],
    video_path: str,
    work_dir: Path,
    progress: Callable[[int, str], None],
    pendulum_model: str | None = None,
    step_alignment: bool = False,
    electricity_model: str | None = None,
    physics_force_model: str | None = None,
    physics_force_experiment: str | None = None,
    wetlab_model: str | None = None,
    wetlab_experiment: str | None = None,
    microscope_model: str | None = None,
    optics_model: str | None = None,
    chem_model: str | None = None,
    chem_experiment: str | None = None,
    bio_model: str | None = None,
    bio_experiment: str | None = None,
    universal_v4_model: str | None = None,
    universal_v4_experiment: str | None = None,
    universal_v5_model: str | None = None,
    universal_v5_experiment: str | None = None,
) -> dict[str, Any]:
    work_dir = Path(work_dir)
    default_runtime = ROOT / (
        ".venv-vla/Scripts/python.exe" if os.name == "nt" else ".venv-vla/bin/python"
    )
    runtime = Path(
        os.environ.get(
            "LAB_ACTION_PYTHON",
            str(default_runtime if default_runtime.is_file() else sys.executable),
        )
    )
    if not runtime.is_file():
        raise FileNotFoundError("缺少推理 Python，请配置 LAB_ACTION_PYTHON")
    command, timeout, message = build_inference_command(
        runtime,
        allowed,
        video_path,
        work_dir,
        pendulum_model=pendulum_model,
        step_alignment=step_alignment,
        electricity_model=electricity_model,
        physics_force_model=physics_force_model,
        physics_force_experiment=physics_force_experiment,
        wetlab_model=wetlab_model,
        wetlab_experiment=wetlab_experiment,
        microscope_model=microscope_model,
        optics_model=optics_model,
        chem_model=chem_model,
        chem_experiment=chem_experiment,
        bio_model=bio_model,
        bio_experiment=bio_experiment,
        universal_v4_model=universal_v4_model,
        universal_v4_experiment=universal_v4_experiment,
        universal_v5_model=universal_v5_model,
        universal_v5_experiment=universal_v5_experiment,
    )
    progress(8, "等待动作模型")
    with _INFERENCE_LOCK:
        work_dir.mkdir(parents=True, exist_ok=True)
        progress(15, message)
        _run(command, work_dir / "predict.log", timeout)
    result = json.loads((work_dir / "observations.json").read_text(encoding="utf-8"))
    model_info = dict(result.get("modelInfo") or {})
    spec_root: Path | None = None
    if "--universal-v5-dir" in command:
        spec_root = Path(command[command.index("--universal-v5-dir") + 1])
    elif "--universal-v4-dir" in command:
        spec_root = Path(command[command.index("--universal-v4-dir") + 1])
    elif "--model-dir" in command:
        spec_root = Path(command[command.index("--model-dir") + 1]).parent
    if spec_root is not None:
        decoder = (
            command[command.index("--temporal-decoder") + 1]
            if "--temporal-decoder" in command
            else "threshold"
        )
        manifest_path = spec_root / "DEPLOYMENT.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                model_info["specialistModelId"] = manifest.get("model_id")
                model_info["specialistDir"] = spec_root.name
                model_info["decoder"] = decoder
            except Exception:
                pass
    elif model_info.get("mode") == "pendulum_fusion":
        try:
            model_info["manifestHashes"] = {
                name: hashlib.sha256((ROOT / "backend/models" / name / "DEPLOYMENT.json").read_bytes()).hexdigest()
                for name in ("pendulum-round5", "pendulum-round5-masked")
            }
        except OSError as exc:
            logging.warning("Cannot identify pendulum fusion benchmark: %s", exc)
    elif not pendulum_model or pendulum_model == "legacy":
        model_info.setdefault("specialistModelId", "universal")
    if model_info:
        result["modelInfo"] = model_info
    progress(95, "动作识别完成，正在自动打分")
    return result


def observer_for(protocol: dict[str, Any]) -> Callable:
    allowed = sorted(
        {label for step in protocol["steps"] for label in step["acceptedLabels"]}
    )
    exp_id = protocol.get("id")
    # Pure 19/19 unified mode (LAB_UNIVERSAL_V5_MODEL=all) takes precedence over all specialists
    if exp_id in UNIVERSAL_V5_ALL_EXPERIMENTS:
        v5_model = resolve_universal_v5_model()
        if v5_model == "all" and universal_v5_available():
            return partial(
                observe_universal_video,
                allowed,
                universal_v5_model=v5_model,
                universal_v5_experiment=exp_id,
            )
    if exp_id == PENDULUM_EXPERIMENT:
        configured = os.environ.get("LAB_PENDULUM_MODEL", "").strip().lower()
        model = configured or DEFAULT_PENDULUM_MODEL
        if model not in PENDULUM_MODELS:
            logging.warning(
                "LAB_PENDULUM_MODEL=%r is not one of %s; using %s",
                configured, ", ".join(PENDULUM_MODELS), DEFAULT_PENDULUM_MODEL,
            )
            model = DEFAULT_PENDULUM_MODEL
        step_alignment = (
            os.environ.get("LAB_PENDULUM_STEP_ALIGNMENT", "0").strip().lower()
            in ("1", "true", "yes")
        )
        return partial(
            observe_universal_video,
            allowed,
            pendulum_model=model,
            step_alignment=step_alignment,
        )
    if protocol.get("id") == ELECTRICITY_EXPERIMENT:
        elec_model = resolve_electricity_model()
        if elec_model == "real33_joint_w20" and electricity_specialist_available():
            return partial(
                observe_universal_video,
                allowed,
                electricity_model=elec_model,
            )
    if protocol.get("id") in PHYSICS_FORCE_EXPERIMENTS:
        pf_model = resolve_physics_force_model(experiment_id=protocol["id"])
        if pf_model == "wave5_v5" and physics_force_v5_available():
            return partial(
                observe_universal_video,
                allowed,
                physics_force_model=pf_model,
                physics_force_experiment=protocol["id"],
            )
    if protocol.get("id") == MICROSCOPE_EXPERIMENT:
        mic_model = resolve_microscope_model()
        if mic_model == "wave5_v5" and microscope_v5_available():
            return partial(
                observe_universal_video,
                allowed,
                microscope_model=mic_model,
            )
    if protocol.get("id") in WETLAB_EXPERIMENTS:
        wl_model = resolve_wetlab_model()
        if wl_model == "wave4_v5" and wetlab_v5_available():
            return partial(
                observe_universal_video,
                allowed,
                wetlab_model=wl_model,
                wetlab_experiment=protocol["id"],
            )
    if protocol.get("id") == OPTICS_EXPERIMENT:
        opt_model = resolve_optics_model()
        if opt_model == "wave6_v5" and optics_v5_available():
            return partial(observe_universal_video, allowed, optics_model=opt_model)
    if protocol.get("id") in CHEM_EXPERIMENTS:
        ch_model = resolve_chem_model()
        if ch_model == "wave7_v5" and chem_v5_available():
            return partial(observe_universal_video, allowed, chem_model=ch_model, chem_experiment=protocol["id"])
    if protocol.get("id") in BIO_EXPERIMENTS:
        bi_model = resolve_bio_model()
        if bi_model == "wave7_v5" and bio_v5_available():
            return partial(observe_universal_video, allowed, bio_model=bi_model, bio_experiment=protocol["id"])
    if protocol.get("id") in UNIVERSAL_V5_EXPERIMENTS:
        v5_model = resolve_universal_v5_model()
        if v5_model == "v5_vjepa2" and universal_v5_available():
            return partial(
                observe_universal_video,
                allowed,
                universal_v5_model=v5_model,
                universal_v5_experiment=protocol["id"],
            )
    if protocol.get("id") in UNIVERSAL_V4_EXPERIMENTS:
        v4_model = resolve_universal_v4_model()
        if v4_model == "v4_2" and universal_v4_available():
            return partial(
                observe_universal_video,
                allowed,
                universal_v4_model=v4_model,
                universal_v4_experiment=protocol["id"],
            )
    if protocol.get("id") in PHYSICS_FORCE_EXPERIMENTS:
        pf_model = resolve_physics_force_model(experiment_id=protocol["id"])
        if pf_model == "wave3c_heads" and physics_force_specialist_available():
            return partial(
                observe_universal_video,
                allowed,
                physics_force_model=pf_model,
                physics_force_experiment=protocol["id"],
            )
    if protocol.get("id") in WETLAB_EXPERIMENTS:
        wl_model = resolve_wetlab_model()
        if wl_model == "wave2_heads" and wetlab_specialist_available():
            return partial(
                observe_universal_video,
                allowed,
                wetlab_model=wl_model,
                wetlab_experiment=protocol["id"],
            )
    if protocol.get("id") == MICROSCOPE_EXPERIMENT:
        mic_model = resolve_microscope_model()
        if mic_model == "wave3_heads" and microscope_specialist_available():
            return partial(
                observe_universal_video,
                allowed,
                microscope_model=mic_model,
            )
    return partial(observe_universal_video, allowed)
