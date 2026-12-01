"""Served post-processing defaults, loaded from a hash-locked config derived from selection.json.

单一口径来源：`output/accuracy-bottleneck-20261102-claude/selection.json`（claude 用训练来源 3 折
交叉验证选出，含哈希锁定）。`ml/predict_universal_video.py` 不再手写魔法数，而是通过本模块读取
`ml/config/postprocess-default.json`；该文件由 `python -m ml.postprocess_defaults --write` 从
selection.json 生成，记录了 selection.json 的 SHA-256 与自身契约 SHA-256，两边任何一侧被改动都会
在加载时报错，避免"手抄数字"和静默漂移。

三块参数与两种用法：
- `legacy`：改前的线上常数（= selection.json 的 `current`）；
- `selected`：CV 选出的新常数（= selection.json 的 `selected`）；
- `scenes`：按场景组合的常数（第 13 步的"分场景"建议）。组合规则写进配置：每个字段注明取自
  `current` 还是 `selected`，所以仍然只依赖 selection.json，不出现手抄数值。当前规则是
  「单摆(mechanics) 保留旧平滑跨度、门限与最短段取 CV 值；其余场景全部取 CV 值」。

`served` 字段决定线上实际用哪一块：`legacy`（默认，线上不变）/ `selected` / `scene`。
回退：`python -m ml.postprocess_defaults --write --legacy-as-default`（等价于 `--serve legacy`）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ml/config/postprocess-default.json"
SELECTION = ROOT / "output/accuracy-bottleneck-20261102-claude/selection.json"
FIELDS = ("smoothing_windows", "background_bias", "minimum_confidence", "minimum_segment_seconds")
SERVED_MODES = ("legacy", "selected", "scene")
SCENE_NAMES = ("mechanics", "default")
SCENE_PRESETS = ("mechanics_only", "uniform")
# 每个字段取自 selection.json 的哪一块；这是"分场景"的全部内容，没有额外数值。
# mechanics_only：只给单摆保留旧平滑跨度；uniform：两个场景都保留旧平滑跨度（= 第13步 middle）。
_MECHANICS_KEEP_SMOOTH = {"smoothing_windows": "current", "background_bias": "selected",
                          "minimum_confidence": "selected", "minimum_segment_seconds": "selected"}
SCENE_RECIPES = {
    "mechanics_only": {"mechanics": dict(_MECHANICS_KEEP_SMOOTH), "default": dict.fromkeys(FIELDS, "selected")},
    "uniform": {"mechanics": dict(_MECHANICS_KEEP_SMOOTH), "default": dict(_MECHANICS_KEEP_SMOOTH)},
}


@dataclass(frozen=True)
class PostprocessDefaults:
    smoothing_windows: int
    background_bias: float
    minimum_confidence: float
    minimum_segment_seconds: float

    def as_dict(self) -> dict:
        return asdict(self)


def _selection_digest(selection: dict) -> str:
    """与 ml/cv_postprocess.selection_hash 同一规则（这里重新实现以避免循环导入）。"""
    body = {k: v for k, v in selection.items() if k not in ("evidence", "seconds", "sha256")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _contract(payload: dict) -> str:
    keys = ("source", "source_sha256", "selected", "legacy", "scenes", "scene_preset", "served")
    body = {key: payload[key] for key in keys}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _params(block: dict) -> PostprocessDefaults:
    missing = [name for name in FIELDS if name not in block]
    if missing:
        raise ValueError(f"post-processing defaults missing fields: {missing}")
    return PostprocessDefaults(
        smoothing_windows=int(block["smoothing_windows"]),
        background_bias=float(block["background_bias"]),
        minimum_confidence=float(block["minimum_confidence"]),
        minimum_segment_seconds=float(block["minimum_segment_seconds"]),
    )


def scene_of(experiment: str | None) -> str:
    """单摆（mechanics）单独成场景，其余走 default。"""
    return "mechanics" if experiment == "mechanics" else "default"


def load(path: Path | None = None) -> dict:
    config_path = CONFIG if path is None else Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if _contract(payload) != payload.get("contract_sha256"):
        raise ValueError(f"{config_path} contract hash mismatch; regenerate with --write")
    if payload["served"] not in SERVED_MODES:
        raise ValueError(f"unknown served mode: {payload['served']}")
    source = Path(payload["source"])
    if not source.is_absolute():
        source = ROOT / source
    if source.exists():
        selection = json.loads(source.read_text(encoding="utf-8"))
        if _selection_digest(selection) != payload["source_sha256"]:
            raise ValueError(f"{source} changed since the defaults were generated; rerun --write")
    result = {"selected": _params(payload["selected"]), "legacy": _params(payload["legacy"]),
              "scenes": {name: _params(payload["scenes"][name]["values"]) for name in payload["scenes"]},
              "served_name": payload["served"],
              "contract_sha256": payload["contract_sha256"], "source_sha256": payload["source_sha256"]}
    if "mstcn2_calibrated" in payload:
        result["mstcn2_calibrated"] = _params(payload["mstcn2_calibrated"])
    return result


def default_params(path: Path | None = None) -> PostprocessDefaults:
    return load(path)["selected"]


def legacy_params(path: Path | None = None) -> PostprocessDefaults:
    return load(path)["legacy"]


def mstcn2_calibrated_params(path: Path | None = None) -> PostprocessDefaults:
    loaded = load(path)
    if "mstcn2_calibrated" in loaded:
        return loaded["mstcn2_calibrated"]
    return PostprocessDefaults(
        smoothing_windows=5,
        background_bias=0.0,
        minimum_confidence=0.4,
        minimum_segment_seconds=1.0,
    )


def scene_params(name: str, path: Path | None = None) -> PostprocessDefaults:
    loaded = load(path)
    if name not in loaded["scenes"]:
        raise ValueError(f"unknown scene {name!r}")
    return loaded["scenes"][name]


def serve(experiment: str | None = None, path: Path | None = None) -> PostprocessDefaults:
    """线上实际使用的常数：由 `served` 字段决定；`scene` 模式下按实验取场景块。"""
    loaded = load(path)
    mode = loaded["served_name"]
    if mode == "scene":
        return loaded["scenes"][scene_of(experiment)]
    return loaded[mode]


def write_config(source: Path | None = None, target: Path | None = None, serve_as: str = "legacy",
                 scene_preset: str = "mechanics_only") -> dict:
    """从 selection.json 生成默认配置；数值只从该文件复制，分场景只写组合规则。"""
    if serve_as not in SERVED_MODES:
        raise ValueError(f"serve_as must be one of {SERVED_MODES}")
    if scene_preset not in SCENE_PRESETS:
        raise ValueError(f"scene_preset must be one of {SCENE_PRESETS}")
    selection_path = SELECTION if source is None else Path(source)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    digest = _selection_digest(selection)
    if selection.get("sha256") and selection["sha256"] != digest:
        raise ValueError(f"{selection_path} self hash mismatch")
    blocks = {"current": selection["current"], "selected": selection["selected"]}
    scenes = {}
    for name, recipe in SCENE_RECIPES[scene_preset].items():
        scenes[name] = {"recipe": dict(recipe),
                        "values": {field: blocks[recipe[field]][field] for field in FIELDS}}
    payload = {
        "source": str(selection_path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": digest,
        "selected": _params(selection["selected"]).as_dict(),
        "legacy": _params(selection["current"]).as_dict(),
        "scenes": scenes,
        "scene_preset": scene_preset,
        "served": serve_as,
        "note": "Generated from selection.json by ml/postprocess_defaults.py; do not edit by hand. "
                "'served' 决定线上默认：legacy=不改线上，selected=CV 新常数，scene=按场景组合；"
                "'scene_preset' 决定场景规则：mechanics_only / uniform。",
    }
    payload["contract_sha256"] = _contract(payload)
    target_path = CONFIG if target is None else Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the defaults config from selection.json")
    parser.add_argument("--source", type=Path, default=SELECTION)
    parser.add_argument("--target", type=Path, default=CONFIG)
    parser.add_argument("--serve", choices=SERVED_MODES, default="legacy",
                        help="which block the served pipeline uses; legacy keeps online scoring unchanged")
    parser.add_argument("--scene-preset", choices=SCENE_PRESETS, default="mechanics_only",
                        help="mechanics_only: 只给单摆保留旧平滑跨度；uniform: 两个场景都保留")
    parser.add_argument("--legacy-as-default", action="store_true", help="alias of --serve legacy")
    args = parser.parse_args()
    serve_as = "legacy" if args.legacy_as_default else args.serve
    if args.write:
        payload = write_config(args.source, args.target, serve_as, args.scene_preset)
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return
    loaded = load(args.target)
    shown = {}
    for key, value in loaded.items():
        if isinstance(value, PostprocessDefaults):
            shown[key] = value.as_dict()
        elif key == "scenes":
            shown[key] = {name: params.as_dict() for name, params in value.items()}
        else:
            shown[key] = value
    print(json.dumps(shown, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
