"""Decision table for v3 + DINOv2 blend tiers, and a diagnosis of the redox/titration regressions.

Read-only, CPU only, no training. Tiers come from a fixed list; the weight curve only tests
whether any feasible weight avoids the regressions and selects nothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import audit_v3_dino_blend as audit
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, sharpen
from predict_universal_video import MODEL_DIR, load_members
from train_hand_context_model import probabilities
from train_temporal_segmentation import SUSPECT_SOURCES, window_head_probabilities

ACTIONS = semantic.ACTIONS
TEMPERATURE = 0.9
TIERS = {
    "v3": (None, "线上基线"),
    "dino": (1.0, "训练来源 CV 选分支，未看留出"),
    "blend_0.50": (0.5, "固定比例，看过留出后才列入"),
    "blend_0.58": (0.58, "看过留出的研究参数"),
    "blend_0.92": (0.92, "训练来源 OOF 按宏召回选出（RGB 头代替 v3），选择本身未看留出"),
}
WEAK = ("wire_connect", "pull_scale", "heat", "weigh", "drip_titrate")
CURVE = np.round(np.arange(0, 1.001, 0.1), 2)
REDOX, TITRATION = "BV1xa1hYHE6C", "titration-2-BV1j7411f7gv"
SHEET_TILES = 12


def blended(v3_p: np.ndarray, dino_p: np.ndarray, weight: float | None) -> np.ndarray:
    return v3_p if weight is None else sharpen((1 - weight) * v3_p + weight * dino_p, TEMPERATURE)


def scope_row(y: np.ndarray, p: np.ndarray) -> dict:
    return {"windows": int(len(y)), "correct": int((p.argmax(1) == y).sum()),
            "accuracy": audit.accuracy(y, p), "macro_recall": audit.macro(y, p)}


def predicted_counter(y: np.ndarray, p: np.ndarray, truth: str) -> dict:
    return {ACTIONS[c]: n for c, n in Counter(p[y == ACTIONS.index(truth)].argmax(1).tolist()).most_common(6)}


def source_counts(train: list[dict]) -> dict:
    result = {}
    for action in ("drip_titrate", "pour_transfer"):
        index = ACTIONS.index(action)
        per = Counter()
        for video in train:
            per[video["id"]] += int((video["labels"] == index).sum())
        top = [(k, v) for k, v in per.most_common(8) if v]
        result[action] = {"windows": int(sum(per.values())), "videos": sum(v > 0 for v in per.values()), "top": top}
    return result


def oof_confusion(path: Path) -> dict:
    with np.load(path) as stored:
        y = stored["truth"]
        return {arm: {"drip_recall": float((stored[arm][y == ACTIONS.index("drip_titrate")].argmax(1) == ACTIONS.index("drip_titrate")).mean()),
                      "drip_to_pour": float((stored[arm][y == ACTIONS.index("drip_titrate")].argmax(1) == ACTIONS.index("pour_transfer")).mean())}
                for arm in ("rgb", "dino", "dinohand")}


def contact_sheet(video: dict, frames_dir: Path, path: Path, wrong_only: np.ndarray) -> None:
    drip = np.flatnonzero((video["labels"] == ACTIONS.index("drip_titrate")) & wrong_only)
    frames = sorted(frames_dir.glob("frame_*.jpg"))
    tiles = []
    for window in drip[np.linspace(0, len(drip) - 1, SHEET_TILES).astype(int)]:
        second = float(video["times"][window])
        image = cv2.resize(cv2.imread(str(frames[min(int(second * 5), len(frames) - 1)])), (240, 135))
        cv2.putText(image, f"{second:.0f}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(image)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, SHEET_TILES, 4)]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/dinov2-20261102")
    parser.add_argument("--output", type=Path, default=ROOT / "output/blend-decision-20261102-claude")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    train_a, annotated = semantic.annotated_videos(None, device)
    train_p, pendulum = semantic.pendulum_videos(None, device)
    inputs = dino.Inputs(args.work / "features", ROOT / "output/hand-crop-20261102/features", annotated + pendulum)
    members = {arm: load_arm(args.work / "candidate", arm, device) for arm in ("dino", "dinohand")}
    head, _ = load_members(MODEL_DIR, device)
    cache: dict = {}

    def branches(video: dict) -> dict:
        key = (id(video["rgb"]), len(video["times"]))
        if key not in cache:
            parts = {arm: probabilities(members[arm], inputs(video, arm), device) for arm in members}
            cache[key] = {"v3": window_head_probabilities(head, video, device), **parts,
                          "candidate": (parts["dino"] + parts["dinohand"]) / 2}
        return cache[key]

    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in audit.steps.EXPERIMENT_BY_VIDEO]
    clean = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    flagged = {v["id"] for v in pendulum if v["source"] in SUSPECT_SOURCES}
    table = {}
    for name, (weight, origin) in TIERS.items():
        def fn(video: dict, w: float | None = weight) -> np.ndarray:
            parts = branches(video)
            return blended(parts["v3"], parts["candidate"], w)

        rows = audit.step_results(fn, annotated, pendulum)
        flat = {video: row for video, row in rows.items() if video not in flagged}
        raw = {v["id"]: fn(v) for v in annotated + pendulum}
        bench = {v["id"]: audit.bench_mask(raw[v["id"]]) for v in pendulum}
        page = {v["id"]: audit.page_mask(v, raw[v["id"]], False) for v in mapped}
        join = lambda videos, source: (np.concatenate([v["labels"] for v in videos]), np.concatenate([source[v["id"]] for v in videos]))
        y_ind, p_ind = join(independent, raw)
        table[name] = {"origin": origin, "weight_dino": weight,
                       "pendulum_6": scope_row(*join(pendulum, bench)), "pendulum_4": scope_row(*join(clean, bench)),
                       "other_16": scope_row(*join(annotated, raw)), "other_15": scope_row(y_ind, p_ind),
                       "page_13": scope_row(*join(mapped, page)),
                       "steps_19_videos": audit.step_summary(rows), "steps_17_videos": audit.step_summary(flat),
                       "weak_recall": {a: float((p_ind[y_ind == ACTIONS.index(a)].argmax(1) == ACTIONS.index(a)).mean()) for a in WEAK}}
        print(name, {k: round(table[name][k]["accuracy"] * 100, 2) for k in ("pendulum_6", "pendulum_4", "other_16", "other_15", "page_13")},
              table[name]["steps_19_videos"]["agree"], table[name]["steps_17_videos"]["agree"], table[name]["steps_17_videos"]["total"], flush=True)

    videos = {v["id"]: v for v in mapped}
    diagnosis = {"oof_on_training_sources": oof_confusion(args.work / "model/oof.npz"), "training_support": source_counts(train_a + train_p), "videos": {}}
    for key in (REDOX, TITRATION):
        video = videos[key]
        parts = branches(video)
        y = video["labels"]
        entry = {"label_windows": {ACTIONS[c]: n for c, n in Counter(y.tolist()).most_common(8)}, "branches": {}}
        for branch in ("v3", "dino", "dinohand", "candidate"):
            page = audit.page_mask(video, parts[branch], False)
            predicted = page.argmax(1)
            entry["branches"][branch] = {"page_accuracy": float((predicted == y).mean()),
                                         "drip_predicted_as": predicted_counter(y, page, "drip_titrate"),
                                         "background_predicted_as": predicted_counter(y, page, "background"),
                                         "share_predicted_pour": float((predicted == ACTIONS.index("pour_transfer")).mean())}
        entry["curve"] = [{"weight": float(w),
                           "page_accuracy": float((audit.page_mask(video, blended(parts["v3"], parts["candidate"], float(w)), False).argmax(1) == y).mean()),
                           "drip_recall": float((audit.page_mask(video, blended(parts["v3"], parts["candidate"], float(w)), False)[y == ACTIONS.index("drip_titrate")].argmax(1) == ACTIONS.index("drip_titrate")).mean())}
                          for w in CURVE]
        diagnosis["videos"][key] = entry
        print(key, json.dumps(entry, ensure_ascii=False), flush=True)
    with (ROOT / "output/dataset-audit-20261102-claude/split.csv").open(encoding="utf-8-sig") as stream:
        frames_dir = {row["video_id"]: Path(row["frames_dir"]) for row in csv.DictReader(stream)}
    candidate_page = audit.page_mask(videos[REDOX], branches(videos[REDOX])["candidate"], False).argmax(1)
    contact_sheet(videos[REDOX], frames_dir[REDOX], args.output / "redox-drip-misread-as-pour.jpg", candidate_page == ACTIONS.index("pour_transfer"))
    print("support", diagnosis["training_support"], diagnosis["oof_on_training_sources"], flush=True)
    (args.output / "decision.json").write_text(json.dumps({"tiers": table, "diagnosis": diagnosis}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
