"""Compare DINOv2 window heads with the served RGB head, then judge on a real upload.

Base heads and late blends are chosen only from leave-source-out folds of the training videos.
Each blend's confidence is matched to the single RGB head on out-of-fold predictions. Held-out
videos and the real upload are scored afterwards, once selection is on disk.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import match_temperature, sharpen
from compare_on_real_video import judged
from lab_operation_image_probe import load_backbone
from predict_universal_video import MODEL_DIR, encode_video, load_members, window_times
from train_hand_context_model import fit_arm, hand_inputs, probabilities, select_arm
from train_temporal_segmentation import FOLDS, SEED, allowed_for, evaluate_tests, fold_sources, macro_recall, window_head_probabilities

BASE_ARMS = ("rgb", "dino", "dinohand", "vithand")


class Inputs:
    """Window features per arm; step scoring passes bare rgb arrays, so videos match by rgb object."""

    def __init__(self, dino_dir: Path, vit_dir: Path, videos: list[dict]) -> None:
        self.stored = {}
        for video in videos:
            self.add(video, dino_dir, vit_dir)

    def add(self, video: dict, dino_dir: Path, vit_dir: Path) -> None:
        with np.load(dino_dir / f"{video['id']}.npz") as dino, np.load(vit_dir / f"{video['id']}.npz") as vit:
            self.stored[id(video["rgb"])] = {"global": dino["global"], "hand": dino["hand"], "present": dino["present"],
                                             "vit": vit["features"], "vit_present": vit["present"]}

    def __call__(self, video: dict, arm: str) -> np.ndarray:
        stored = self.stored[id(video["rgb"])]
        if arm == "rgb":
            return semantic.window_inputs(video, semantic.ARM)
        if arm == "dino":
            if len(stored["global"]) != len(video["rgb"]):
                raise ValueError("DINOv2 features are not aligned with RGB features")
            return semantic.window_inputs({"rgb": stored["global"], "times": video["times"]}, semantic.ARM)
        if arm == "dinohand":
            return hand_inputs(len(video["rgb"]), video["times"], stored["hand"], stored["present"])
        return hand_inputs(len(video["rgb"]), video["times"], stored["vit"], stored["vit_present"])


def blend_names() -> list[str]:
    names = [*BASE_ARMS]
    for size in (2, 3):
        names += ["+".join(combo) for combo in itertools.combinations(BASE_ARMS, size)]
    return names


def cross_validate(train: list[dict], inputs: Inputs, device, output: Path) -> dict:
    collected, truth, video_ids, times, folds = {arm: [] for arm in BASE_ARMS}, [], [], [], []
    for fold, held in enumerate(fold_sources(train, FOLDS, SEED)):
        inner = [v for v in train if v["source"] not in held]
        outer = [v for v in train if v["source"] in held]
        truth += [v["labels"] for v in outer]
        video_ids += [np.full(len(v["labels"]), v["id"]) for v in outer]
        times += [v["times"] for v in outer]
        folds += [np.full(len(v["labels"]), fold) for v in outer]
        for arm in BASE_ARMS:
            member = fit_arm(inner, inputs, arm, device, SEED + fold)
            collected[arm] += [probabilities([member], inputs(v, arm), device) for v in outer]
            print("fold", fold, arm, flush=True)
    y = np.concatenate(truth)
    outputs = {arm: np.concatenate(values) for arm, values in collected.items()}
    # 保存未校准的折外概率，后续门控和校准实验不用重训。手部支持率未存，可由 Inputs 的手部输入末列复算。
    np.savez_compressed(output / "oof.npz", truth=y, video=np.concatenate(video_ids), time=np.concatenate(times),
                        fold=np.concatenate(folds), actions=np.asarray(semantic.ACTIONS),
                        **{arm: values.astype(np.float32) for arm, values in outputs.items()})
    trials, temperatures = [], {}
    for name in blend_names():
        p = np.mean([outputs[arm] for arm in name.split("+")], axis=0)
        predicted = p.argmax(1)
        trials.append({"arm": name, "accuracy": float((predicted == y).mean()), "macro_recall": macro_recall(y, predicted)})
        temperatures[name] = match_temperature(p, outputs["rgb"])
    return {"trials": trials, "selected": select_arm(trials), "temperatures": temperatures}


def save_members(directory: Path, members: dict[str, list], chosen: str, temperature: float) -> None:
    """Heads, normalization and the feature protocol needed to run the candidate again."""
    for arm in chosen.split("+"):
        for index, (model, mean, std) in enumerate(members[arm]):
            save_file({key: value.cpu() for key, value in model.state_dict().items()},
                      str(directory / f"{arm}-member-{index}.safetensors"))
            np.savez_compressed(directory / f"{arm}-member-{index}-normalization.npz", mean=mean, std=std)
    (directory / "config.json").write_text(json.dumps({
        "actions": semantic.ACTIONS, "arms": chosen.split("+"), "temperature": temperature, "members": len(members[chosen.split("+")[0]]),
        "backbone": "facebook/dinov2-base CLS tokens, ImageNet normalization, 224 input",
        "global_views": "image_views pad and center, 1536 per frame, centered by video mean",
        "hand_view": "crop_square around fill_boxes hand box, 768 per frame, frames without box count as the video mean",
        "windows": "semantic.window_inputs for dino, train_hand_context_model.hand_inputs for dinohand; 5 FPS, 6 context frames, step 3",
    }, ensure_ascii=False, indent=1), encoding="utf-8")


def real_video(review_path: Path, rgb_device) -> dict:
    review = json.loads(review_path.read_text(encoding="utf-8"))
    rgb = encode_video(Path(review["video"]["path"]), rgb_device)
    times = window_times(len(rgb))
    intervals = [{"start_s": s["start_s"], "end_s": s["end_s"], "action": s["label_id"]}
                 for s in review["segments"] if s["label_id"] in semantic.ACTIONS]
    return {"id": review["video"]["id"], "rgb": rgb, "times": times, "labels": np.zeros(len(times), np.int64),
            "intervals": intervals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/dinov2-20261102")
    parser.add_argument("--vit-features", type=Path, default=ROOT / "output/hand-crop-20261102/features")
    parser.add_argument("--real-vit-features", type=Path, default=ROOT / "output/hand-crop-20261102/real-video/features")
    parser.add_argument("--review", type=Path, default=ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; choose a new output directory")
    args.output.mkdir(parents=True)
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone
    train = annotated_train + pendulum_train
    inputs = Inputs(args.work / "features", args.vit_features, train + annotated_tests + pendulum_tests)

    selection = cross_validate(train, inputs, device, args.output)
    # 选择在碰留出视频之前写盘，防止事后按测试结果改选。
    (args.output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=1), encoding="utf-8")
    print("selected", selection["selected"], flush=True)
    chosen = selection["selected"]["arm"]
    temperature = selection["temperatures"][chosen]["temperature"]
    arms = chosen.split("+")
    members = {arm: [fit_arm(train, inputs, arm, device, SEED + seed) for seed in range(args.seeds)]
               for arm in {*arms, "rgb"}}
    save_members(args.output, members, chosen, temperature)
    head_members, _ = load_members(MODEL_DIR, device)

    def candidate(video: dict) -> np.ndarray:
        blend = np.mean([probabilities(members[arm], inputs(video, arm), device) for arm in arms], axis=0)
        return sharpen(blend, temperature) if len(arms) > 1 else blend

    def v3(video: dict) -> np.ndarray:
        return window_head_probabilities(head_members, video, device)

    report = {"selection": selection, "temperature": temperature,
              "baseline_v3": evaluate_tests(v3, annotated_tests, pendulum_tests, device),
              "control_rgb": evaluate_tests(lambda v: np.mean([probabilities(members["rgb"], inputs(v, "rgb"), device)], axis=0),
                                            annotated_tests, pendulum_tests, device),
              "candidate": evaluate_tests(candidate, annotated_tests, pendulum_tests, device),
              "limitations": ["AI-reviewed weak labels on public videos that earlier work has already inspected.",
                              "Real upload was also inspected earlier and has one source only."]}
    upload = real_video(args.review, device)
    inputs.add(upload, args.work / "real-video-features", args.real_vit_features)
    allowed = allowed_for("mechanics")
    report["real_upload"] = {"v3": judged("v3", v3(upload), upload["times"], upload["intervals"], allowed),
                             "candidate": judged("candidate", candidate(upload), upload["times"], upload["intervals"], allowed)}
    report["elapsed_seconds"] = time.monotonic() - started
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
