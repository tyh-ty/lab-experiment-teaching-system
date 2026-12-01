"""Same-scope comparison of v3, the DINOv2 blends and V-JEPA 2, with the regressions listed.

Heads stay as trained: the CV-selected candidate comes from its run; other V-JEPA tiers reuse
that protocol and exist only to answer whether a combination is worth pursuing, since they
are looked at on the held-out set and are not unbiased choices.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import audit_v3_dino_blend as audit
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
import train_vjepa2_context_model as vjepa
from calibrate_hand_context_model import load_arm, sharpen
from compare_on_real_video import judged
from decide_blend_tier import REDOX, TITRATION, WEAK, predicted_counter, scope_row
from lab_operation_image_probe import load_backbone
from predict_universal_video import MODEL_DIR, load_members, restrict, smooth
from train_hand_context_model import fit_arm, probabilities
from train_temporal_segmentation import SEED, SUSPECT_SOURCES, allowed_for, window_head_probabilities

ACTIONS = semantic.ACTIONS
TEMPERATURE = 0.9
SEEDS = 5
DINO_WORK = ROOT / "output/dinov2-20261102"
HAND_WORK = ROOT / "output/hand-crop-20261102"
OBSERVE = (99.8, 143.0)


def observe_phase(p: np.ndarray, times: np.ndarray, allowed: list[str]) -> dict:
    smoothed = smooth(restrict(p, ACTIONS, allowed))
    picked = (times >= OBSERVE[0]) & (times < OBSERVE[1])
    winners = smoothed[picked].argmax(1)
    top = int(np.bincount(winners, minlength=len(ACTIONS)).argmax())
    return {"top_class": ACTIONS[top], "top_class_share": round(float((winners == top).mean()), 3),
            "top_class_mean_probability": round(float(smoothed[picked, top].mean()), 3),
            "observe_timing_recall": round(float((winners == ACTIONS.index("observe_timing")).mean()), 3)}


def tier_report(fn, annotated: list[dict], pendulum: list[dict], upload: dict) -> dict:
    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in audit.steps.EXPERIMENT_BY_VIDEO]
    clean = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    flagged = {v["id"] for v in pendulum if v["source"] in SUSPECT_SOURCES}
    raw = {v["id"]: fn(v) for v in annotated + pendulum}
    bench = {v["id"]: audit.bench_mask(raw[v["id"]]) for v in pendulum}
    page = {v["id"]: audit.page_mask(v, raw[v["id"]], False) for v in mapped}

    def join(videos: list[dict], source: dict) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate([v["labels"] for v in videos]), np.concatenate([source[v["id"]] for v in videos])

    rows = audit.step_results(fn, annotated, pendulum)
    y_ind, p_ind = join(independent, raw)
    videos = {v["id"]: v for v in mapped}
    special = {}
    for key in (REDOX, TITRATION):
        y = videos[key]["labels"]
        special[key] = {"page_accuracy": float((page[key].argmax(1) == y).mean()),
                        "drip_windows": int((y == ACTIONS.index("drip_titrate")).sum()),
                        "drip_predicted_as": predicted_counter(y, page[key], "drip_titrate"),
                        "background_predicted_as": predicted_counter(y, page[key], "background")}
    allowed = allowed_for("mechanics")
    upload_p = fn(upload)
    real = judged("tier", upload_p, upload["times"], upload["intervals"], allowed)
    real["observe_phase"] = observe_phase(upload_p, upload["times"], allowed)
    real["evidence_during_observe"] = audit.evidence_inside(real["observations"], *OBSERVE)
    return {"pendulum_6": scope_row(*join(pendulum, bench)), "pendulum_4": scope_row(*join(clean, bench)),
            "other_16": scope_row(*join(annotated, raw)), "other_15": scope_row(y_ind, p_ind), "page_13": scope_row(*join(mapped, page)),
            "steps_19_videos": audit.step_summary(rows), "steps_17_videos": audit.step_summary({k: r for k, r in rows.items() if k not in flagged}),
            "weak_recall": {a: float((p_ind[y_ind == ACTIONS.index(a)].argmax(1) == ACTIONS.index(a)).mean()) for a in WEAK},
            "per_video_page": {k: float((page[k].argmax(1) == videos[k]["labels"]).mean()) for k in page},
            "special": special, "upload": real}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/vjepa2-20261102")
    parser.add_argument("--output", type=Path, default=ROOT / "output/vjepa2-eval-20261102-claude")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    train_a, annotated = semantic.annotated_videos(backbone, device)
    train_p, pendulum = semantic.pendulum_videos(backbone, device)
    del backbone
    train = train_a + train_p
    inputs = vjepa.Inputs(DINO_WORK / "features", HAND_WORK / "features", train + annotated + pendulum)
    upload = dino.real_video(ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json", device)
    inputs.add(upload, DINO_WORK / "real-video-features", HAND_WORK / "real-video/features")
    earlier = json.loads((args.work / "model/report.json").read_text(encoding="utf-8"))
    selected, selected_temperature = earlier["selection"]["selected"]["arm"], earlier["temperature"]
    head, _ = load_members(MODEL_DIR, device)
    members = {arm: load_arm(DINO_WORK / "candidate", arm, device) for arm in ("dino", "dinohand")}
    if "vjepa" in selected:
        members["vjepa"] = load_arm(args.work / "model", "vjepa", device)
    else:
        members["vjepa"] = [fit_arm(train, inputs, "vjepa", device, SEED + seed) for seed in range(SEEDS)]
    cache: dict = {}

    def part(video: dict, name: str) -> np.ndarray:
        key = (id(video["rgb"]), len(video["times"]), name)
        if key not in cache:
            cache[key] = window_head_probabilities(head, video, device) if name == "v3" else probabilities(members[name], inputs(video, name), device)
        return cache[key]

    def mix(video: dict, weights: dict[str, float], temperature: float = TEMPERATURE) -> np.ndarray:
        return sharpen(sum(w * part(video, name) for name, w in weights.items()), temperature)

    half_dino = {"dino": 0.5, "dinohand": 0.5}
    tiers = {
        "v3": ("线上基线", lambda v: part(v, "v3")),
        "dino": ("训练来源 CV 选分支", lambda v: mix(v, half_dino)),
        "blend_0.50": ("固定比例，看过留出后列入", lambda v: mix(v, {"v3": 0.5, "dino": 0.25, "dinohand": 0.25})),
        "blend_0.58": ("看过留出的研究参数", lambda v: mix(v, {"v3": 0.42, "dino": 0.29, "dinohand": 0.29})),
        "vjepa_cv": (f"训练来源 CV 选出：{selected}", lambda v: mix(v, {a: 1 / len(selected.split("+")) for a in selected.split("+")},
                                                               selected_temperature) if "+" in selected else mix(v, {selected: 1.0}, 1.0)),
        "vjepa_only": ("单分支对照", lambda v: mix(v, {"vjepa": 1.0}, 1.0)),
        "v3_vjepa_0.50": ("研究组合，看过留出", lambda v: mix(v, {"v3": 0.5, "vjepa": 0.5})),
        "v3_dino_vjepa": ("研究组合，看过留出", lambda v: mix(v, {"v3": 1 / 3, "dino": 1 / 6, "dinohand": 1 / 6, "vjepa": 1 / 3})),
    }
    report = {"selected": selected, "temperature": selected_temperature, "selection": earlier["selection"], "tiers": {}}
    for name, (origin, fn) in tiers.items():
        report["tiers"][name] = {"origin": origin, **tier_report(fn, annotated, pendulum, upload)}
        item = report["tiers"][name]
        print(name, {k: round(item[k]["accuracy"] * 100, 2) for k in ("pendulum_6", "pendulum_4", "other_16", "other_15", "page_13")},
              "steps", item["steps_19_videos"]["agree"], item["steps_17_videos"]["agree"], flush=True)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
