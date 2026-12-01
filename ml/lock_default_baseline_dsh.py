"""把第 20 步的默认路径评测固化成可一键复跑、可对账的基线，并做配置漂移自检。

默认路径 = `ml/config/action-model-default.json`（0.58 融合）+ `ml/config/postprocess-default.json`
的 `served`（legacy 5/0.5/2.0），评测入口 `ml/eval_default_path_dsh.py`，不手传参。

用法：
  python -m ml.lock_default_baseline_dsh --write-manifest   # 只用当前配置重新登记清单与期望值
  python -m ml.lock_default_baseline_dsh                    # 漂移自检（不跑推理）
  python -m ml.lock_default_baseline_dsh --verify           # 漂移自检 + 真跑评测并逐项比对

只读两个配置文件，不写它们；产物写到 output/accuracy-caliber-dsh-20261102/default-baseline-lock/。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "output/accuracy-caliber-dsh-20261102/default-baseline-lock"
MANIFEST = OUT / "manifest.json"
EVAL = ROOT / "ml/eval_default_path_dsh.py"
EVAL_OUTPUT = ROOT / "output/accuracy-caliber-dsh-20261102/default-path-20261103/report.json"
MODEL_CONFIG = ROOT / "ml/config/action-model-default.json"
POST_CONFIG = ROOT / "ml/config/postprocess-default.json"
CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def effective_values() -> dict:
    import blend_defaults
    import postprocess_defaults

    model = blend_defaults.load_defaults()
    post = postprocess_defaults.serve()
    return {
        "action_model": {"mode": model.mode, "blend_weight": model.blend_weight,
                         "temperature": model.temperature, "redox_bg_adaptive": model.redox_bg_adaptive},
        "postprocess": {"served_mode": postprocess_defaults.load()["served_name"], **post.as_dict()},
    }


def inventory() -> dict:
    import csv

    with open(ROOT / "output/dataset-audit-20261102-claude/split.csv", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "heldout"]
    heldout = [{"video_id": row["video_id"], "source": row["source"], "independent": row["independent"]}
               for row in rows]
    import numpy as np

    windows = {}
    with np.load(CACHE, allow_pickle=False) as cache:
        for item in heldout:
            key = f"test_{item['video_id']}_v3"
            if key in cache:
                windows[item["video_id"]] = int(cache[key].shape[0])
    from evaluate_universal_steps import EXPERIMENT_BY_VIDEO

    step_ids = [vid for vid in windows if "-independent" in vid]
    step_ids += [vid for vid in EXPERIMENT_BY_VIDEO if vid in windows]
    step_scope = [{"video_id": vid,
                   "experiment": EXPERIMENT_BY_VIDEO.get(vid, "mechanics" if "-independent" in vid else "unknown"),
                   "label_grid_windows": windows.get(vid)} for vid in step_ids]
    return {"heldout_videos": len(heldout), "heldout": heldout,
            "label_grid_windows": windows,
            "step_scope_videos": len(step_scope), "step_scope": step_scope}


def load_eval(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def expected_from(report: dict) -> dict:
    steps = report["steps_by_arm_under_blend"]["legacy"]
    return {
        "windows": {name: round(value["accuracy"], 6) for name, value in report["window_default"].items()},
        "v3_reference_windows": {name: round(value["accuracy"], 6)
                                 for name, value in report["window_v3_reference"].items()},
        "steps_19": {"agree": steps["steps_19"]["agree"], "steps": steps["steps_19"]["steps"],
                     "hit": steps["steps_19"]["hit"], "miss": steps["steps_19"]["miss"],
                     "false": steps["steps_19"]["false"]},
        "steps_17": {"agree": steps["steps_17"]["agree"], "steps": steps["steps_17"]["steps"],
                     "hit": steps["steps_17"]["hit"], "miss": steps["steps_17"]["miss"],
                     "false": steps["steps_17"]["false"]},
        "pendulum_non_pendulum": {"pendulum": f"{steps['steps_19']['pendulum_agree']}/{steps['steps_19']['pendulum_total']}",
                                  "non_pendulum": f"{steps['steps_19']['non_pendulum_agree']}/{steps['steps_19']['non_pendulum_total']}"},
        "balanced_accuracy": round(steps["steps_19"]["balanced_accuracy"], 6),
    }


def drift_check(manifest: dict) -> dict:
    current_hashes = {"action_model": sha256(MODEL_CONFIG), "postprocess": sha256(POST_CONFIG)}
    current_values = effective_values()
    drift = {"hashes_match": {}, "values_match": {}}
    for key, path_key in (("action_model", "action_model"), ("postprocess", "postprocess")):
        drift["hashes_match"][key] = current_hashes[path_key] == manifest["hashes"][path_key]
    for key in ("action_model", "postprocess"):
        drift["values_match"][key] = current_values[key] == manifest["effective_values"][key]
    drift["current_hashes"] = current_hashes
    drift["current_values"] = current_values
    drift["clean"] = all(drift["hashes_match"].values()) and all(drift["values_match"].values())
    return drift


def verify(manifest: dict) -> dict:
    done = subprocess.run([sys.executable, "-u", str(EVAL)], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=False)
    if done.returncode != 0:
        return {"ran": False, "returncode": done.returncode, "stderr_tail": done.stderr[-800:]}
    actual = expected_from(load_eval(EVAL_OUTPUT))
    expected = manifest["expected"]
    comparison = {"windows_match": {}, "steps_match": True}
    for name, value in expected["windows"].items():
        got = actual["windows"][name]
        comparison["windows_match"][name] = abs(got - value) < 1e-6
    for scope in ("steps_19", "steps_17"):
        for field in ("agree", "steps", "hit", "miss", "false"):
            if actual[scope][field] != expected[scope][field]:
                comparison["steps_match"] = False
                comparison[f"{scope}_{field}"] = [actual[scope][field], expected[scope][field]]
    comparison["balanced_accuracy_match"] = abs(actual["balanced_accuracy"] - expected["balanced_accuracy"]) < 1e-6
    comparison["all_match"] = (all(comparison["windows_match"].values()) and comparison["steps_match"]
                               and comparison["balanced_accuracy_match"])
    return {"ran": True, "returncode": done.returncode, "actual": actual, "comparison": comparison}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true", help="re-record hashes, values and expected metrics")
    parser.add_argument("--verify", action="store_true", help="also re-run the evaluation and compare")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.write_manifest:
        if not EVAL_OUTPUT.exists():
            raise FileNotFoundError("run ml/eval_default_path_dsh.py first to produce the reference numbers")
        manifest = {
            "entry_point": "ml/eval_default_path_dsh.py",
            "command": "python -m ml.lock_default_baseline_dsh --verify",
            "hashes": {"action_model": sha256(MODEL_CONFIG), "postprocess": sha256(POST_CONFIG)},
            "files": {"action_model": str(MODEL_CONFIG.relative_to(ROOT)).replace("\\", "/"),
                      "postprocess": str(POST_CONFIG.relative_to(ROOT)).replace("\\", "/")},
            "effective_values": effective_values(),
            "expected": expected_from(load_eval(EVAL_OUTPUT)),
            "inventory": inventory(),
            "protocol": {
                "windows": "0.5 秒切窗（predict_universal_video.window_times）与服务端平滑（平滑 5）",
                "action_model": "v3+DINO 0.58 融合，T=0.9，概率来自 ml/config/action-model-default.json",
                "postprocess": "legacy：smoothing 5 / conf 0.5 / min_seg 2.0 / background_bias 0.0",
                "no_manual_params": True,
            },
        }
        MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        import csv as _csv

        experiments = {row["video_id"]: row["experiment"] for row in manifest["inventory"]["step_scope"]}
        with open(OUT / "inputs.csv", "w", encoding="utf-8-sig", newline="") as stream:
            writer = _csv.writer(stream)
            writer.writerow(["video_id", "kind", "experiment", "label_grid_windows", "in_step_scope"])
            for item in manifest["inventory"]["heldout"]:
                video_id = item["video_id"]
                writer.writerow([video_id, "heldout", experiments.get(video_id, ""),
                                 manifest["inventory"]["label_grid_windows"].get(video_id),
                                 "yes" if video_id in experiments else "no"])
        print(json.dumps({"written": str(MANIFEST), "hashes": manifest["hashes"],
                          "expected": manifest["expected"]}, ensure_ascii=False, indent=1))
        return

    if not MANIFEST.exists():
        raise FileNotFoundError(f"{MANIFEST} missing; run --write-manifest first")
    manifest = load_eval(MANIFEST)
    drift = drift_check(manifest)
    result = {"drift": drift}
    if args.verify:
        result["verify"] = verify(manifest)
    (OUT / "drift-check.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"clean": drift["clean"], "hashes_match": drift["hashes_match"],
                      "values_match": drift["values_match"],
                      **({"verify_all_match": result["verify"].get("comparison", {}).get("all_match")}
                         if args.verify else {})}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
