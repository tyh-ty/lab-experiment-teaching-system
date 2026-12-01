"""Batch-export the installed action pipeline without changing its inference logic."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import predict_universal_video as served
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from experiment_evaluation import build_protocol, evaluate_experiment

SCHEMA = "lab-action-export-v1"


def reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"Nonfinite numeric literal is not valid manifest JSON: {value}")


def finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        reject_nonfinite_json(value)
    return result


def resolve_options() -> argparse.Namespace:
    options = served.build_parser().parse_args([
        "--video", "unused.mp4", "--work-dir", "unused", "--allowed", "background"])
    if options.action_model not in ("v3", "v3_dino_blend"):
        raise ValueError("Unknown resolved action model")
    if not math.isfinite(options.blend_weight) or not 0 <= options.blend_weight <= 1:
        raise ValueError("Resolved blend weight must be finite and in [0,1]")
    if not math.isfinite(options.blend_temperature) or options.blend_temperature <= 0:
        raise ValueError("Resolved temperature must be finite and positive")
    return options


def local_path(value: str, base: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def read_manifest(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonfinite_json, parse_float=finite_json_float)
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("Manifest must contain a nonempty items array")
    seen = set()
    for row in items:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", row["id"]):
            raise ValueError("Each item needs a safe 1-80 character id")
        if row["id"] in seen:
            raise ValueError("Manifest item ids must be unique")
        seen.add(row["id"])
        if bool(row.get("video")) == bool(row.get("rgb_features")):
            raise ValueError("Choose exactly one of video or rgb_features")
        if bool(row.get("experiment_id")) == bool(row.get("allowed_actions")):
            raise ValueError("Choose exactly one of experiment_id or allowed_actions")
        if row.get("rgb_features") and row.get("feature_fps") != served.RGB_FPS:
            raise ValueError("Precomputed RGB features must explicitly declare feature_fps=5")
        for field in ("video", "rgb_features", "dino_features"):
            if field in row and (not isinstance(row[field], str) or not row[field]):
                raise ValueError(f"{field} must be a nonempty path string")
        if "experiment_id" in row and not isinstance(row["experiment_id"], str):
            raise ValueError("experiment_id must be a string")
        allowed = row.get("allowed_actions")
        if allowed is not None and (not isinstance(allowed, list) or not allowed or
                                    any(not isinstance(a, str) for a in allowed)):
            raise ValueError("allowed_actions must be a nonempty string array")
    return items


def validate_rgb(rgb: np.ndarray) -> np.ndarray:
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 2 or rgb.shape[1] != 1536 or not len(rgb):
        raise ValueError("RGB features must have shape [N>0,1536]")
    if not np.issubdtype(rgb.dtype, np.floating) or not np.isfinite(rgb).all():
        raise ValueError("RGB features must contain finite floating-point values")
    return rgb.astype(np.float32, copy=False)


def validate_dino(path: Path, frames: int) -> None:
    with np.load(path, allow_pickle=False) as features:
        for key, shape in (("global", (frames, 1536)), ("hand", (frames, 768)), ("present", (frames,))):
            if key not in features or features[key].shape != shape:
                raise ValueError(f"DINO {key} must have shape {shape}")
            if not np.isfinite(features[key]).all():
                raise ValueError(f"DINO {key} contains nonfinite values")
            if key != "present" and not np.issubdtype(features[key].dtype, np.floating):
                raise ValueError(f"DINO {key} must contain floating-point features")
        if features["present"].dtype != np.bool_:
            raise ValueError("DINO present must be boolean")


def validate_probabilities(p: np.ndarray, times: np.ndarray, count: int) -> None:
    if p.shape != (len(times), count) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid window probability shape or values")
    if len(times) and (not np.isfinite(times).all() or (np.diff(times) <= 0).any() or
                       not np.allclose(p.sum(1), 1, atol=1e-5)):
        raise ValueError("Window probabilities must sum to one at increasing finite timestamps")


class Exporter:
    def __init__(self) -> None:
        self.options = resolve_options()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(4)
        self.members, self.actions = served.load_members(self.options.model_dir, self.device)
        if self.options.action_model == "v3_dino_blend":
            dino_config = json.loads((self.options.dino_candidate_dir / "config.json").read_text(encoding="utf-8"))
            if dino_config["actions"] != self.actions:
                raise ValueError("v3 and DINO action vocabularies differ")

    def snapshot(self) -> dict:
        files = [ROOT / "ml/config/action-model-default.json", ROOT / "ml/config/postprocess-default.json"]
        return {"resolvedModel": {"mode": self.options.action_model, "blendWeight": self.options.blend_weight,
                                  "temperature": self.options.blend_temperature,
                                  "redoxBgAdaptive": self.options.redox_bg_adaptive},
                "persistedModelDefaults": asdict(served.BLEND_DEFAULTS),
                "postprocess": {"smoothing_windows": served.SMOOTHING_WINDOWS,
                                "minimum_confidence": served.MINIMUM_CONFIDENCE,
                                "minimum_segment_seconds": served.MINIMUM_SEGMENT_SECONDS},
                "configSha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}

    def export_one(self, row: dict, base: Path, work: Path, include_windows: bool) -> dict:
        work.mkdir(parents=True, exist_ok=False)
        protocol = build_protocol(row["experiment_id"]) if row.get("experiment_id") else None
        allowed = (sorted({a for step in protocol["steps"] for a in step["acceptedLabels"]})
                   if protocol else row["allowed_actions"])
        if not allowed or any(a not in self.actions for a in allowed):
            raise ValueError("Allowed actions must be in the exported actionOrder vocabulary")
        video = local_path(row["video"], base) if row.get("video") else work / f"{row['id']}.mp4"
        if row.get("video") and not video.is_file():
            raise FileNotFoundError(f"Video does not exist: {video}")
        rgb = (np.load(local_path(row["rgb_features"], base), allow_pickle=False) if row.get("rgb_features")
               else served.encode_video(video, self.device))
        rgb = validate_rgb(rgb)
        probabilities, times = served.classify(rgb, self.members, self.device)
        if not len(times):
            probabilities = np.empty((0, len(self.actions)), np.float32)
        weight = 0.0
        if self.options.action_model == "v3_dino_blend" and self.options.blend_weight > 0 and len(times):
            explicit = local_path(row["dino_features"], base) if row.get("dino_features") else None
            if row.get("rgb_features") and explicit is None:
                raise ValueError("Feature-only fusion requires aligned dino_features NPZ")
            if explicit is not None and not explicit.is_file():
                raise FileNotFoundError(f"DINO feature file does not exist: {explicit}")
            dino_path = served._resolve_dino_npz(video, work, explicit, device=self.device)
            validate_dino(dino_path, len(rgb))
            dino = served.predict_dinov2_candidate(video, work, times, self.device,
                                                  candidate_dir=self.options.dino_candidate_dir, dino_npz=dino_path)
            probabilities, weight = served.blend_probabilities(
                probabilities, dino, weight_dino=self.options.blend_weight,
                temperature=self.options.blend_temperature, redox_bg_adaptive=self.options.redox_bg_adaptive)
        validate_probabilities(probabilities, times, len(self.actions))
        observations = served.recognize(probabilities, times, self.actions, allowed)
        version = (f"{self.options.model_dir.name}+dinov2(w={weight:.4f},w_cfg={self.options.blend_weight:.2f},"
                   f"T={self.options.blend_temperature},redox_fix={int(self.options.redox_bg_adaptive)})"
                   if weight > 0 else self.options.model_dir.name)
        model_info = {"name": "通用动作识别模型", "mode": "v3_dino_blend" if weight > 0 else "v3",
                      "windows": len(times), "version": version, "blendWeightConfigured": self.options.blend_weight
                      if self.options.action_model == "v3_dino_blend" else 0.0,
                      "blendWeightEffective": weight, "temperature": self.options.blend_temperature,
                      "blendWeightParameterType": "not_applicable" if self.options.action_model == "v3" else
                      "heldout_research_parameter_0.58" if abs(self.options.blend_weight - 0.58) < 1e-4 else "custom_or_prior",
                      "redoxBgAdaptiveEnabled": self.options.redox_bg_adaptive,
                      "modelDirectory": str(self.options.model_dir), "dinoCandidateDirectory": str(self.options.dino_candidate_dir)}
        result = {"id": row["id"], "status": "ok", "input": row, "allowedActions": allowed,
                  "modelInfo": model_info, "observations": observations,
                  "protocol": protocol, "evaluation": evaluate_experiment(protocol, observations, model_info) if protocol else None}
        if include_windows:
            result["windows"] = [{"time": float(t), "probabilities": p.tolist()} for t, p in zip(times, probabilities, strict=True)]
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True, help="A fresh directory; existing directories are refused")
    parser.add_argument("--omit-windows", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output exists; refusing to overwrite")
    items = read_manifest(args.manifest)
    args.work_dir.mkdir(parents=True, exist_ok=False)
    exporter = Exporter()
    snapshot = exporter.snapshot()
    results = []
    for row in items:
        try:
            result = exporter.export_one(row, args.manifest.resolve().parent, args.work_dir / row["id"], not args.omit_windows)
        except Exception as error:  # noqa: BLE001 - Every item failure is exported and makes the CLI exit nonzero.
            result = {"id": row["id"], "status": "error", "error": {"type": type(error).__name__, "message": str(error)}}
        results.append(result)
        print(row["id"], result["status"], flush=True)
    failed = sum(r["status"] == "error" for r in results)
    payload = {"schemaVersion": SCHEMA, "timeUnit": "seconds", "actionOrder": exporter.actions,
               "windowProbabilityStage": "fused_before_experiment_mask_and_smoothing",
               "configuration": snapshot, "summary": {"total": len(results), "successful": len(results) - failed, "failed": failed},
               "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
