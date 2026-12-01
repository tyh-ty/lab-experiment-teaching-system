"""Persist the user-selected action model; environment/CLI overrides still allow rollback."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "config/action-model-default.json"


VALID_MODES = ("v3", "v3_dino_blend", "v3_dino_mstcn2")


@dataclass(frozen=True)
class BlendDefaults:
    mode: str
    blend_weight: float
    temperature: float
    redox_bg_adaptive: bool
    mstcn2_blend_weight: float = 0.5
    fallback: str = "v3_dino_blend"


def load_defaults(path: Path = CONFIG) -> BlendDefaults:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mode = payload["mode"]
    weight = payload["blend_weight"]
    temperature = payload["temperature"]
    adaptive = payload["redox_bg_adaptive"]
    mstcn2_weight = payload.get("mstcn2_blend_weight", 0.5)
    fallback = payload.get("fallback", "v3_dino_blend")
    if mode not in VALID_MODES:
        raise ValueError("Unknown default action model")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Default blend weight must be a finite number in [0, 1]")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Default blend temperature must be positive and finite")
    if not isinstance(adaptive, bool):
        raise TypeError("Default redox_bg_adaptive must be boolean")
    if isinstance(mstcn2_weight, bool) or not isinstance(mstcn2_weight, (int, float)) or not math.isfinite(mstcn2_weight) or not 0 <= mstcn2_weight <= 1:
        raise ValueError("Default mstcn2_blend_weight must be a finite number in [0, 1]")
    if fallback not in VALID_MODES:
        raise ValueError("Unknown fallback action model")
    return BlendDefaults(mode, float(weight), float(temperature), adaptive, float(mstcn2_weight), fallback)


def set_default_mode(mode: str, path: Path = CONFIG) -> BlendDefaults:
    """Persist a mode switch for the next inference subprocess, preserving blend settings."""
    if mode not in VALID_MODES:
        raise ValueError("Unknown default action model")
    load_defaults(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["mode"] = mode
    # Close before replacing on Windows; readers see either complete old or new JSON.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)
    return load_defaults(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=VALID_MODES)
    args = parser.parse_args()
    settings = set_default_mode(args.mode) if args.mode else load_defaults()
    print(json.dumps(asdict(settings)))
