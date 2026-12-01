"""Zero-self-filming pendulum optimization sweep over Blender weights and hand-visibility gates.

Evaluates 4 synthetic training configurations (replace_public+b3d only, zero real training videos)
x 4 DINOv2 hand fusion gates on held-out real videos (real_test, val01, all_real) using the
exact train_pendulum_round5.score() pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKTREE_ML = ROOT / ".claude/worktrees/pendulum-dataset-accuracy-4840b4/ml"
os.environ.setdefault("LAB_PROJECT_ROOT", str(ROOT))
if str(WORKTREE_ML) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ML))
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

import train_pendulum_round2 as r2  # noqa: E402
import train_pendulum_round4 as r4  # noqa: E402
import train_pendulum_round5 as r5  # noqa: E402
import train_pendulum_round5_b3d as b3d_mod  # noqa: E402
import validate_round5_video as val  # noqa: E402

DEFAULT_OUTPUT = r5.OUT / "run/report-zeroself-tuning.json"
REPEATS = 2
GATES = ("default_50_50", "soft_seen", "hard_seen_025", "dino_only")


def combine_gate(p_rgb: np.ndarray, p_dino: np.ndarray, p_hand: np.ndarray, seen: np.ndarray, gate: str) -> np.ndarray:
    """Combine RGB and global/hand DINOv2 probabilities according to gate policy."""
    if gate == "default_50_50":
        p_d = 0.5 * p_dino + 0.5 * p_hand
    elif gate == "soft_seen":
        alpha = 0.5 * np.clip(seen, 0.0, 1.0)[:, None]
        p_d = (1.0 - alpha) * p_dino + alpha * p_hand
    elif gate == "hard_seen_025":
        p_d = np.where((seen < 0.25)[:, None], p_dino, 0.5 * p_dino + 0.5 * p_hand)
    elif gate == "dino_only":
        p_d = p_dino
    else:
        raise ValueError(f"Unknown gate: {gate}")
    return (1.0 - r2.DEFAULT_BLEND_WEIGHT) * p_rgb + r2.DEFAULT_BLEND_WEIGHT * p_d


def compute_gate_means(runs: list[dict]) -> dict:
    """Compute cross-repeat mean metrics per gate and split."""
    means: dict[str, dict] = {}
    for gate in GATES:
        gate_runs = [run["gates"][gate] for run in runs]
        splits = list(gate_runs[0].keys())
        means[gate] = {}
        for sp in splits:
            means[gate][sp] = {
                "acc": float(np.mean([gr[sp]["accuracy"] for gr in gate_runs])),
                "macro": float(np.mean([gr[sp]["macro_recall"] for gr in gate_runs])),
                "hit": float(np.mean([gr[sp]["steps"]["hit"] for gr in gate_runs])),
                "steps": gate_runs[0][sp]["steps"]["steps"],
                "recall": {
                    cls_name: float(np.mean([(gr[sp]["per_class"][cls_name]["recall"] or 0.0) for gr in gate_runs]))
                    for cls_name in gate_runs[0][sp]["per_class"]
                },
            }
    return means


def run_sweep(output_path: Path, repeats: int = REPEATS, resume: bool = False) -> None:
    selection = json.loads((r5.ROUND4_RUN / "selection.json").read_text(encoding="utf-8"))
    recipe, config = selection["recipe"], selection["selected"]["config"]
    if config["fusion"] != 1.0:
        raise ValueError(f"Expected fusion=1.0, got {config['fusion']}")

    existing: dict | None = None
    if output_path.exists():
        if not resume:
            raise FileExistsError(f"Output exists (pass --resume to continue): {output_path}")
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("repeats") != repeats:
            raise ValueError(f"Existing repeats mismatch in {output_path}: {existing.get('repeats')} vs {repeats}")

    started = time.monotonic()
    torch.set_num_threads(max(4, (os.cpu_count() or 8) - 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = r5.load_data(device)
    store = data["store"]
    b3d_v4 = b3d_mod.load_set(r5.ROOT / "datasets/simple-pendulum/b3d-20261123")
    b3d_v5 = b3d_mod.load_set(r5.ROOT / "datasets/simple-pendulum/b3d-20261124")
    for video in b3d_v4 + b3d_v5:
        store.add(video, r5.FEATURES / "dino" / f"{video['id']}.npz")

    extra = val.video_dict("val01")
    store.add(extra, r5.FEATURES / "dino" / "val01.npz")
    every_real = [data["real"][n] for n in r5.names()]
    test = [data["real"][n] for n in r5.names("test")]

    arms = (
        {"name": "v4_w1.0", "synthetic": b3d_v4, "w": 1.0},
        {"name": "v4_w0.5", "synthetic": b3d_v4, "w": 0.5},
        {"name": "v4_w0.25", "synthetic": b3d_v4, "w": 0.25},
        {"name": "v4v5_w0.2", "synthetic": b3d_v4 + b3d_v5, "w": 0.2},
    )

    if existing is not None:
        report = existing
    else:
        report = {
            "recipe": recipe,
            "config": config,
            "repeats": repeats,
            "gates": list(GATES),
            "b3d_v4_videos": len(b3d_v4),
            "b3d_v5_videos": len(b3d_v5),
            "arms": {},
        }

    done_arms = [k for k, v in report["arms"].items() if isinstance(v, dict) and "mean" in v]
    print(f"ZEROSELF_START device={device} resume={resume} done={done_arms}", flush=True)

    with b3d_mod.fast_balanced_weights():
        for arm_spec in arms:
            arm_name = arm_spec["name"]
            synthetic = arm_spec["synthetic"]
            w = arm_spec["w"]
            syn_sources = {v["source"] for v in synthetic}

            existing_arm = report["arms"].get(arm_name)
            if isinstance(existing_arm, dict) and "mean" in existing_arm and len(existing_arm.get("runs", [])) == repeats:
                print(f"SKIP {arm_name} already completed", flush=True)
                continue

            runs = list(existing_arm.get("runs", [])) if isinstance(existing_arm, dict) else []
            for repeat in range(len(runs), repeats):
                fit_t0 = time.monotonic()
                seeds = [r5.SEED + 100000 * repeat + 7000 + s for s in range(5)]
                with b3d_mod.synthetic_sampling(syn_sources, w):
                    members = r4.fit_recipe(recipe, {**data, "extras": data["r4_extras"] + synthetic}, set(), device, seeds)
                fit_dt = time.monotonic() - fit_t0

                raw_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

                def get_raw(v: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    times = v["times"]
                    key = (
                        id(v["rgb"]),
                        len(times),
                        float(times[0]) if len(times) else -1.0,
                        float(times[-1]) if len(times) else -1.0,
                    )
                    cached = raw_cache.get(key)
                    if cached is None:
                        hx = store.inputs(v, "dinohand")
                        p_rgb = r2.probabilities(members["rgb"], store.inputs(v, "rgb"), device)
                        p_dino = r2.probabilities(members["dino"], store.inputs(v, "dino"), device)
                        p_hand = r2.probabilities(members["dinohand"], hx, device)
                        seen = hx[:, -1].copy()
                        cached = (p_rgb, p_dino, p_hand, seen)
                        raw_cache[key] = cached
                    return cached

                gate_results: dict[str, dict] = {}
                for gate in GATES:
                    def pred_fn(v: dict, g: str = gate) -> np.ndarray:
                        p_rgb, p_dino, p_hand, seen = get_raw(v)
                        return combine_gate(p_rgb, p_dino, p_hand, seen, g)

                    res_rt = r5.score(test, pred_fn, pred_fn, config)
                    res_val = r5.score([extra], pred_fn, pred_fn, config)
                    res_all = r5.score(every_real, pred_fn, pred_fn, config)
                    gate_results[gate] = {"real_test": res_rt, "val01": res_val, "all_real": res_all}

                    rt_b = r5.brief(res_rt)
                    v_b = r5.brief(res_val)
                    print(
                        f"[{arm_name} r={repeat} {gate:13s}] fit={fit_dt:.0f}s "
                        f"RT acc={rt_b['acc']:5.2f}% mac={rt_b['macro']:5.2f}% step={rt_b['steps'][0]}/{rt_b['steps'][3]} "
                        f"diam={rt_b['recall']['测量摆球直径']:.3f} | "
                        f"VAL acc={v_b['acc']:5.2f}% mac={v_b['macro']:5.2f}% step={v_b['steps'][0]}/{v_b['steps'][3]} "
                        f"diam={v_b['recall']['测量摆球直径']:.3f}",
                        flush=True,
                    )

                runs.append({"repeat": repeat, "seeds": seeds, "fit_seconds": round(fit_dt, 2), "gates": gate_results})
                report["arms"][arm_name] = {
                    "synthetic_videos": len(synthetic),
                    "synthetic_weight": w,
                    "runs": runs,
                }
                b3d_mod._write_report(output_path, report)

            mean = compute_gate_means(runs)
            report["arms"][arm_name] = {
                "synthetic_videos": len(synthetic),
                "synthetic_weight": w,
                "runs": runs,
                "mean": mean,
            }
            for gate in GATES:
                m_rt = mean[gate]["real_test"]
                m_val = mean[gate]["val01"]
                m_all = mean[gate]["all_real"]
                print(
                    f"MEAN {arm_name:10s} {gate:13s} | "
                    f"RT {m_rt['acc']*100:5.2f}%/{m_rt['macro']*100:5.2f}% {m_rt['hit']:.1f}/{m_rt['steps']} diam={m_rt['recall']['测量摆球直径']:.3f} | "
                    f"VAL {m_val['acc']*100:5.2f}%/{m_val['macro']*100:5.2f}% {m_val['hit']:.1f}/{m_val['steps']} diam={m_val['recall']['测量摆球直径']:.3f} | "
                    f"ALL {m_all['acc']*100:5.2f}%/{m_all['macro']*100:5.2f}% {m_all['hit']:.1f}/{m_all['steps']}",
                    flush=True,
                )
            b3d_mod._write_report(output_path, report)

    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    b3d_mod._write_report(output_path, report)
    print(f"ZEROSELF_DONE report={output_path} elapsed={report['elapsed_seconds']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_sweep(args.output, repeats=args.repeats, resume=args.resume)


if __name__ == "__main__":
    main()
