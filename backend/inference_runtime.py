"""Bound CPU inference parallelism when several local vision models coexist."""

import logging
import os

logger = logging.getLogger(__name__)


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    logger.warning("Invalid %s=%r; using default %d", name, raw, default)
    return default


def resolve_cpu_thread_config() -> tuple[int, int]:
    """Derive intra/inter-op thread counts from CPU cores with env overrides."""
    cpu_count = os.cpu_count() or 2
    default_intra = max(1, min(4, cpu_count // 2)) if cpu_count >= 2 else 1
    default_inter = 1
    intra = _parse_positive_int_env("LAB_ORT_INTRA_THREADS", default_intra)
    inter = _parse_positive_int_env("LAB_ORT_INTER_THREADS", default_inter)
    return intra, inter


def create_cpu_session(model_path):
    import onnxruntime as ort

    intra, inter = resolve_cpu_thread_config()
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra
    options.inter_op_num_threads = inter
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
