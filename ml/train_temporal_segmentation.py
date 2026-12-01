"""Whole-video temporal segmentation on the frozen RGB features of the universal model.

The served head judges each window from the past 3 seconds. Uploaded videos are complete,
so this dilated TCN reads context on both sides. Configuration and blend weight come only
from leave-source-out folds of the training videos; held-out videos are scored afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import evaluate_universal_steps as steps
import train_universal_semantic_model as semantic
from experiment_evaluation import build_protocol
from lab_operation_image_probe import load_backbone
from mstcn2_model import FrameFeatureStore, MSTCN2, VALID_FEATURE_SETS
from predict_universal_video import (
    DINO_CANDIDATE_DIR,
    MODEL_DIR,
    RGB_FPS,
    blend_probabilities,
    load_members,
    restrict,
    window_times,
)
from train_universal_action_model import fit as fit_window_head

FEATURES = 1536
TRAIN_STEPS = 1200
CROP_FRAMES = 1024
VIDEOS_PER_STEP = 4
SMOOTHING_WEIGHT = 0.15
FOLDS = 3
SEED = 20261102
GAP_FILL_SECONDS = 0.6
GRID = (
    {"hidden": 128, "layers": 6, "stages": 1, "dropout": 0.5},
    {"hidden": 128, "layers": 8, "stages": 1, "dropout": 0.5},
    {"hidden": 128, "layers": 6, "stages": 3, "dropout": 0.5},
    {"hidden": 128, "layers": 8, "stages": 3, "dropout": 0.5},
)
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)
MAX_ACCURACY_DROP = 0.01
BASE_BLEND_WEIGHT = 0.58
BASE_BLEND_TEMPERATURE = 0.9
# 既有来源审计判定与训练片段疑似同源，保守口径把它们排除。
SUSPECT_SOURCES = {"BV13HmhBxELP", "BV16Q7wzTEHB"}
# 画面很像，可能同系列，交叉验证时放进同一折。
SAME_SERIES = ("BV164d9BfEor", "BV1s64y1i747")


class Stage(nn.Module):
    def __init__(self, width: int, classes: int, config: dict) -> None:
        super().__init__()
        self.enter = nn.Conv1d(width, config["hidden"], 1)
        self.dilated = nn.ModuleList(nn.Conv1d(config["hidden"], config["hidden"], 3, padding=2**i, dilation=2**i)
                                     for i in range(config["layers"]))
        self.mix = nn.ModuleList(nn.Conv1d(config["hidden"], config["hidden"], 1) for _ in range(config["layers"]))
        self.dropout = nn.Dropout(0.3)
        self.leave = nn.Conv1d(config["hidden"], classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enter(x)
        for dilated, mix in zip(self.dilated, self.mix, strict=True):
            x = x + self.dropout(mix(torch.relu(dilated(x))))
        return self.leave(x)


class TemporalSegmenter(nn.Module):
    """Input [batch, features, time]; returns the logits of every refinement stage."""

    def __init__(self, width: int, classes: int, config: dict) -> None:
        super().__init__()
        self.input_dropout = nn.Dropout(config["dropout"])
        self.first = Stage(width, classes, config)
        self.refine = nn.ModuleList(Stage(classes, classes, config) for _ in range(config["stages"] - 1))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs = [self.first(self.input_dropout(x))]
        for stage in self.refine:
            outputs.append(stage(outputs[-1].softmax(1)))
        return outputs


def window_frames(times: np.ndarray, frame_count: int) -> np.ndarray:
    """Same frame a window ends on in the served model."""
    return np.minimum((times * RGB_FPS).astype(int), frame_count - 1)


def frame_labels(video: dict) -> np.ndarray:
    """Per-frame targets; -1 is unlabelled. Short gaps inside one action are filled."""
    frames = window_frames(video["times"], len(video["rgb"]))
    target = np.full(len(video["rgb"]), -1, np.int64)
    target[frames] = video["labels"]
    for index in range(1, len(frames)):
        same = video["labels"][index] == video["labels"][index - 1]
        if same and video["times"][index] - video["times"][index - 1] <= GAP_FILL_SECONDS:
            target[frames[index - 1]:frames[index]] = video["labels"][index]
    return target


def segmentation_loss(outputs: list[torch.Tensor], target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    total = torch.zeros((), device=target.device)
    for logits in outputs:
        total = total + nn.functional.cross_entropy(logits, target, weight=weight, ignore_index=-1, label_smoothing=0.1)
        logp = logits.log_softmax(1)
        change = (logp[:, :, 1:] - logp[:, :, :-1].detach()).clamp(-4, 4)
        total = total + SMOOTHING_WEIGHT * change.pow(2).mean()
    return total / len(outputs)


def build_segmenter(width: int, classes: int, config: dict, arch: str = "mstcn") -> nn.Module:
    if arch == "mstcn":
        return TemporalSegmenter(width, classes, config)
    if arch == "mstcn2":
        return MSTCN2(width, classes, config)
    raise ValueError(f"Unsupported architecture: {arch!r}")


def fit_segmenter(
    videos: list[dict],
    classes: int,
    config: dict,
    device,
    seed: int,
    train_steps: int = TRAIN_STEPS,
    arch: str = "mstcn",
    feature_store: FrameFeatureStore | None = None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if feature_store is None:
        centered = [video["rgb"] - video["rgb"].mean(0) for video in videos]
        pooled = np.concatenate(centered)
        mean, std = pooled.mean(0), pooled.std(0) + 1e-6
        del pooled
        width = FEATURES
    else:
        centered = [feature_store.get(video["rgb"]) for video in videos]
        mean, std = feature_store.compute_normalization(centered)
        width = centered[0].shape[1]
    inputs = [torch.from_numpy((x - mean) / std).T.to(device) for x in centered]
    targets = [frame_labels(video) for video in videos]
    counts = np.bincount(np.concatenate(targets)[np.concatenate(targets) >= 0], minlength=classes).clip(1)
    weight = torch.from_numpy(counts ** -0.5 / np.mean(counts ** -0.5)).float().to(device)
    labelled = [np.flatnonzero(target >= 0) for target in targets]
    model = build_segmenter(width, classes, config, arch=arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=train_steps)
    model.train()
    for _ in range(train_steps):
        optimizer.zero_grad()
        for index in rng.integers(len(videos), size=VIDEOS_PER_STEP):
            center = int(rng.choice(labelled[index]))
            start = max(0, center - int(rng.integers(CROP_FRAMES)))
            x = inputs[index][:, start:start + CROP_FRAMES][None]
            y = torch.from_numpy(targets[index][start:start + CROP_FRAMES])[None].to(device)
            (segmentation_loss(model(x), y, weight) / VIDEOS_PER_STEP).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
    return model.eval(), mean, std


def segment_probabilities(
    members: list,
    rgb: np.ndarray,
    device,
    feature_store: FrameFeatureStore | None = None,
) -> np.ndarray:
    """Per-frame ensemble probabilities for a whole video."""
    centered = feature_store.get(rgb) if feature_store is not None else rgb - rgb.mean(0)
    results = []
    with torch.inference_mode():
        for model, mean, std in members:
            x = torch.from_numpy((centered - mean) / std).T[None].to(device)
            results.append(model(x)[-1].softmax(1)[0].T.cpu().numpy())
    return np.mean(results, axis=0)


def window_head_probabilities(members: list, video: dict, device) -> np.ndarray:
    x = semantic.window_inputs(video, semantic.ARM)
    with torch.inference_mode():
        return np.mean([model(torch.from_numpy((x - mean) / std).to(device)).softmax(1).cpu().numpy()
                        for model, mean, std in members], axis=0)


def fold_sources(videos: list[dict], folds: int, seed: int) -> list[set[str]]:
    sources = sorted({video["source"] for video in videos} - set(SAME_SERIES[1:]))
    np.random.default_rng(seed).shuffle(sources)
    held = [set(sources[index::folds]) for index in range(folds)]
    for fold in held:
        if SAME_SERIES[0] in fold:
            fold.update(SAME_SERIES)
    return held


def macro_recall(y: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([(predicted[y == c] == c).mean() for c in np.unique(y)]))


def load_v3_dino_oof(oof_path: Path, videos: list[dict]) -> dict[str, np.ndarray]:
    """Load leave-source-out OOF probabilities blended with served v3+DINOv2 weights."""
    with np.load(oof_path, allow_pickle=False) as stored:
        if list(stored["actions"]) != list(semantic.ACTIONS):
            raise ValueError("OOF actions do not match semantic.ACTIONS")
        video_ids = stored["video"]
        times = stored["time"]
        truth = stored["truth"]
        p_v3_all = stored["rgb"]
        p_dino_all = stored["dino"]
        p_dinohand_all = stored["dinohand"]
    by_video: dict[str, np.ndarray] = {}
    for video in videos:
        mask = video_ids == video["id"]
        if mask.sum() != len(video["labels"]):
            raise ValueError(f"OOF row count mismatch for {video['id']}: {mask.sum()} vs {len(video['labels'])}")
        if not np.allclose(times[mask], video["times"]) or not np.array_equal(truth[mask], video["labels"]):
            raise ValueError(f"OOF times/labels mismatch for {video['id']}")
        p_dino = 0.5 * (p_dino_all[mask] + p_dinohand_all[mask])
        blended, _ = blend_probabilities(
            p_v3_all[mask],
            p_dino,
            weight_dino=BASE_BLEND_WEIGHT,
            temperature=BASE_BLEND_TEMPERATURE,
        )
        by_video[video["id"]] = blended.astype(np.float32)
    return by_video


def select_trial(
    trials: list[dict],
    baseline_accuracy: float,
    max_accuracy_drop: float = MAX_ACCURACY_DROP,
) -> tuple[dict, bool, int]:
    """Pick highest macro_recall subject to accuracy >= baseline_accuracy - max_accuracy_drop."""
    eligible = [item for item in trials if item["accuracy"] >= baseline_accuracy - max_accuracy_drop]
    if eligible:
        return max(eligible, key=lambda item: (item["macro_recall"], item["accuracy"])), True, len(eligible)
    return max(trials, key=lambda item: (item["accuracy"] + item["macro_recall"], item["macro_recall"])), False, 0


def cross_validate(
    train: list[dict],
    device,
    *,
    arch: str = "mstcn",
    feature_store: FrameFeatureStore | None = None,
    base_head: str = "rgb_cv",
    oof_path: Path | None = None,
) -> dict:
    classes = len(semantic.ACTIONS)
    collected = {index: [] for index in range(len(GRID))}
    oof_by_video = None
    if base_head == "v3_dino_oof":
        if oof_path is None:
            raise ValueError("--oof-path is required when --base-head=v3_dino_oof")
        oof_by_video = load_v3_dino_oof(oof_path, train)
    elif base_head != "rgb_cv":
        raise ValueError(f"Unsupported base_head: {base_head!r}")

    head_probabilities, truth = [], []
    for fold, held in enumerate(fold_sources(train, FOLDS, SEED)):
        inner = [video for video in train if video["source"] not in held]
        outer = [video for video in train if video["source"] in held]
        if oof_by_video is not None:
            head_probabilities += [oof_by_video[video["id"]] for video in outer]
        else:
            groups = {semantic.NAME: {"x": np.concatenate([semantic.window_inputs(v, semantic.ARM) for v in inner]),
                                      "y": np.concatenate([v["labels"] for v in inner]),
                                      "sources": np.concatenate([np.full(len(v["labels"]), v["source"]) for v in inner])}}
            head = fit_window_head(groups, {semantic.NAME: classes}, device, SEED + fold)
            head_probabilities += [semantic.predict([head], video, device) for video in outer]
        truth += [video["labels"] for video in outer]
        for index, config in enumerate(GRID):
            members = [fit_segmenter(inner, classes, config, device, SEED + fold, arch=arch, feature_store=feature_store)]
            for video in outer:
                frames = window_frames(video["times"], len(video["rgb"]))
                collected[index].append(segment_probabilities(members, video["rgb"], device, feature_store=feature_store)[frames])
            print("fold", fold, "config", index, "done", flush=True)
    y, head_p = np.concatenate(truth), np.concatenate(head_probabilities)
    baseline_pred = head_p.argmax(1)
    baseline_metrics = {
        "accuracy": float((baseline_pred == y).mean()),
        "macro_recall": macro_recall(y, baseline_pred),
    }
    trials = []
    for index, config in enumerate(GRID):
        segment_p = np.concatenate(collected[index])
        for blend in BLENDS:
            predicted = (blend * segment_p + (1 - blend) * head_p).argmax(1)
            trials.append({"config": config, "blend": blend, "accuracy": float((predicted == y).mean()),
                           "macro_recall": macro_recall(y, predicted)})
    selected, constraint_satisfied, eligible_count = select_trial(trials, baseline_metrics["accuracy"])
    return {
        "baseline": baseline_metrics,
        "max_accuracy_drop": MAX_ACCURACY_DROP,
        "constraint_satisfied": constraint_satisfied,
        "eligible_count": eligible_count,
        "trials": trials,
        "selected": selected,
    }


def score(y: np.ndarray, p: np.ndarray) -> dict:
    return semantic.score(y, p)


def allowed_for(experiment: str) -> list[str]:
    protocol = build_protocol(experiment)
    return sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})


def evaluate_tests(predict: Callable[[dict], np.ndarray], annotated: list[dict], pendulum: list[dict], device) -> dict:
    actions = semantic.ACTIONS
    keep = sorted(actions.index(semantic.PENDULUM_TO_ACTION[label]) for label in semantic.PENDULUM_LABELS)
    per_video, pendulum_y, pendulum_p, clean_y, clean_p = {}, [], [], [], []
    for video in pendulum:
        masked = np.zeros((len(video["labels"]), len(actions)))
        masked[:, keep] = predict(video)[:, keep]
        per_video[video["id"]] = score(video["labels"], masked)
        pendulum_y.append(video["labels"])
        pendulum_p.append(masked)
        if video["source"] not in SUSPECT_SOURCES:
            clean_y.append(video["labels"])
            clean_p.append(masked)
    independent = [video for video in annotated if video["id"] != semantic.SAME_SESSION]
    outputs = {video["id"]: predict(video) for video in independent}
    for video in independent:
        per_video[video["id"]] = score(video["labels"], outputs[video["id"]])
    other_y = np.concatenate([video["labels"] for video in independent])
    other_p = np.concatenate([outputs[video["id"]] for video in independent])
    served = [(video["labels"], restrict(outputs[video["id"]], actions, allowed_for(steps.EXPERIMENT_BY_VIDEO[video["id"]])))
              for video in independent if video["id"] in steps.EXPERIMENT_BY_VIDEO]

    def classify(rgb: np.ndarray, _members, _device) -> tuple[np.ndarray, np.ndarray]:
        times = window_times(len(rgb))
        return predict({"rgb": rgb, "times": times}), times

    steps.classify = classify
    results = [steps.evaluate_video(video, steps.EXPERIMENT_BY_VIDEO[video["id"]], [], device, actions)
               for video in annotated if video["id"] in steps.EXPERIMENT_BY_VIDEO]
    results += [steps.evaluate_video(video, "mechanics", [], device, actions) for video in pendulum]
    predicted = other_p.argmax(1)
    return {
        "pendulum": score(np.concatenate(pendulum_y), np.concatenate(pendulum_p)),
        "pendulum_excluding_suspect_sources": score(np.concatenate(clean_y), np.concatenate(clean_p)),
        "other": score(other_y, other_p),
        "other_excluding_background": score(other_y[other_y != 0], other_p[other_y != 0]),
        "other_restricted_to_experiment": score(np.concatenate([y for y, _ in served]), np.concatenate([p for _, p in served])),
        "steps": steps.summarize(results),
        "per_video": per_video,
        "per_action": {actions[c]: {"windows": int((other_y == c).sum()),
                                    "recall": float((predicted[other_y == c] == c).mean())}
                       for c in sorted(set(other_y.tolist()))},
        "step_results": results,
    }


def make_v3_dino_baseline(
    head_members: list,
    feature_store: FrameFeatureStore,
    device,
    dino_dir: Path = DINO_CANDIDATE_DIR,
) -> Callable[[dict], np.ndarray]:
    """Build held-out baseline matching served universal-v3 + DINOv2 (w=0.58, T=0.9)."""
    import train_hand_context_model as hand_ctx
    from calibrate_hand_context_model import load_arm

    dino_models = {arm: load_arm(dino_dir, arm, device) for arm in ("dino", "dinohand")}
    cache: dict[tuple[int, int], np.ndarray] = {}

    def baseline(video: dict) -> np.ndarray:
        cache_key = (id(video["rgb"]), len(video["times"]))
        if cache_key in cache:
            return cache[cache_key]
        p_v3 = window_head_probabilities(head_members, video, device)
        global_feat, hand_feat, present = feature_store.get_dino_raw(video["rgb"])
        x_dino = semantic.window_inputs({"rgb": global_feat, "times": video["times"]}, semantic.ARM)
        x_hand = hand_ctx.hand_inputs(len(global_feat), video["times"], hand_feat, present)
        p_dino = hand_ctx.probabilities(dino_models["dino"], x_dino, device)
        p_dinohand = hand_ctx.probabilities(dino_models["dinohand"], x_hand, device)
        blended, _ = blend_probabilities(
            p_v3,
            0.5 * (p_dino + p_dinohand),
            weight_dino=BASE_BLEND_WEIGHT,
            temperature=BASE_BLEND_TEMPERATURE,
        )
        cache[cache_key] = blended
        return blended

    return baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/universal-temporal-20261102")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--arch", choices=("mstcn", "mstcn2"), default="mstcn")
    parser.add_argument("--feature-set", choices=VALID_FEATURE_SETS, default="rgb")
    parser.add_argument("--dino-features", type=Path, default=ROOT / "output/dinov2-20261102/features")
    parser.add_argument("--base-head", choices=("rgb_cv", "v3_dino_oof"), default="rgb_cv")
    parser.add_argument("--oof-path", type=Path, default=ROOT / "output/dinov2-20261102/model/oof.npz")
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
    if {v["source"] for v in train} & {v["source"] for v in annotated_tests + pendulum_tests}:
        raise ValueError("Held-out video sources appear in training")

    feature_store: FrameFeatureStore | None = None
    if args.feature_set != "rgb" or args.base_head == "v3_dino_oof":
        feature_store = FrameFeatureStore(args.feature_set, args.dino_features).register(
            train + annotated_tests + pendulum_tests,
            require_dino_path=(args.base_head == "v3_dino_oof"),
        )

    selection = cross_validate(
        train,
        device,
        arch=args.arch,
        feature_store=feature_store,
        base_head=args.base_head,
        oof_path=args.oof_path,
    )
    # 选择在碰留出视频之前写盘，防止事后按测试结果改选。
    (args.output / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=1), encoding="utf-8")
    print("selected", selection["selected"], "baseline", selection["baseline"], flush=True)
    config, blend = selection["selected"]["config"], selection["selected"]["blend"]
    classes = len(semantic.ACTIONS)
    members = [
        fit_segmenter(train, classes, config, device, SEED + seed, arch=args.arch, feature_store=feature_store)
        for seed in range(args.seeds)
    ]
    head_members, _ = load_members(MODEL_DIR, device)

    if args.base_head == "v3_dino_oof":
        assert feature_store is not None
        baseline = make_v3_dino_baseline(head_members, feature_store, device)
    else:
        def baseline(video: dict) -> np.ndarray:
            return window_head_probabilities(head_members, video, device)

    def candidate(video: dict) -> np.ndarray:
        frames = window_frames(video["times"], len(video["rgb"]))
        segment = segment_probabilities(members, video["rgb"], device, feature_store=feature_store)[frames]
        return blend * segment + (1 - blend) * baseline(video)

    report = {
        "arch": args.arch,
        "feature_set": args.feature_set,
        "base_head": args.base_head,
        "selected": selection["selected"],
        "cv_baseline": selection["baseline"],
        "train_videos": [v["id"] for v in train],
        "baseline": evaluate_tests(baseline, annotated_tests, pendulum_tests, device),
        "candidate": evaluate_tests(candidate, annotated_tests, pendulum_tests, device),
        "limitations": ["AI-reviewed weak labels on public videos that earlier work has already inspected.",
                        "Not a teacher gold standard or a new classroom test."],
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for index, (model, mean, std) in enumerate(members):
        save_file({key: value.cpu() for key, value in model.state_dict().items()}, str(args.output / f"member-{index}.safetensors"))
        np.savez_compressed(args.output / f"member-{index}-normalization.npz", mean=mean, std=std)
    (args.output / "config.json").write_text(
        json.dumps(
            {"actions": semantic.ACTIONS, "arch": args.arch, "feature_set": args.feature_set,
             "base_head": args.base_head, "blend": blend, **config},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    for name in ("pendulum", "pendulum_excluding_suspect_sources", "other", "other_excluding_background",
                 "other_restricted_to_experiment", "steps"):
        print(name, "baseline", report["baseline"][name], "candidate", report["candidate"][name], flush=True)


if __name__ == "__main__":
    main()
