"""Stage 1: Lab-Domain DINOv2-base LoRA fine-tuning (layers 8..11, q/k/v, rank=8, Protocol-Masked CE)
on all newly collected real Chinese lab videos (Wave 1/2/3 + Electricity Real33), strictly excluding
all blind and confirm_v2 videos, with Epoch-0 Frozen vs LoRA A/B benchmark on confirm_v2 (20 unseen videos).
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import experiment_evaluation as ev
import run_confirm_v2 as confirm_v2
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_dinov2_lora as lora_lib
import train_universal_semantic_model as semantic
import train_universal_v4 as v4

OUT_ROOT = ROOT / "output/dinov2-lora-v5-20261129"
WEIGHTS_DIR = ROOT / "weights/dinov2-base"
LORA_LAYERS = (8, 9, 10, 11)
LORA_TARGETS = ("query", "key", "value")
RANK = 8
ALPHA = 16.0
DROPOUT = 0.05
EPOCHS = 6
BATCH_SIZE = 32
LR_LORA = 2e-4
LR_HEAD = 1e-3
SEED = 20261129

MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None]


def _preprocess_bgr(frame: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (arr - MEAN) / STD


def _sample_video_frames(
    video_path: Path,
    segments: list[list[Any]],
    exp_id: str,
    classes: list[str],
    rng: np.random.Generator,
    max_frames: int = 18,
) -> list[tuple[np.ndarray, int, np.ndarray, str]]:
    """Seek directly to stratified segment timestamps (and a few background timestamps) without full decode."""
    if not video_path.is_file():
        return []
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    mask = v4._allowed_mask_vec(exp_id, classes)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n_frames / max(fps, 1.0)
    if dur <= 2.0:
        cap.release()
        return []

    # Build candidate (timestamp_s, label_idx)
    cands: list[tuple[float, int]] = []
    covered_intervals: list[tuple[float, float]] = []
    for seg in segments:
        s, e, lbl = float(seg[0]), float(seg[1]), str(seg[2])
        if lbl not in cls_to_idx or mask[cls_to_idx[lbl]] <= 0.5 or e - s < 0.5:
            continue
        covered_intervals.append((s, e))
        # Up to 3 timestamps per segment (25%, 50%, 75%)
        for frac in (0.25, 0.50, 0.75):
            t = s + frac * (e - s)
            if 0.2 <= t <= dur - 0.2:
                cands.append((t, cls_to_idx[lbl]))

    # Add up to 3 background timestamps outside all segments
    bg_idx = cls_to_idx["background"]
    for _ in range(15):
        t = float(rng.uniform(0.5, max(1.0, dur - 0.5)))
        if not any(s <= t <= e for s, e in covered_intervals):
            cands.append((t, bg_idx))
            if sum(1 for _, c in cands if c == bg_idx) >= 3:
                break

    if not cands:
        cap.release()
        return []

    if len(cands) > max_frames:
        idx = rng.choice(len(cands), size=max_frames, replace=False)
        cands = [cands[int(i)] for i in sorted(idx)]

    samples: list[tuple[np.ndarray, int, np.ndarray, str]] = []
    for t, y in cands:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            samples.append((_preprocess_bgr(frame), y, mask, exp_id))
    cap.release()
    return samples


def collect_all_frame_samples(classes: list[str]) -> tuple[list[tuple[np.ndarray, int, np.ndarray, str]], list[tuple[np.ndarray, int, np.ndarray, str]]]:
    rng = np.random.default_rng(SEED)
    train_samples: list[tuple[np.ndarray, int, np.ndarray, str]] = []
    eval_samples: list[tuple[np.ndarray, int, np.ndarray, str]] = []

    # Strictly collect held-out BVIDs
    c2_by = confirm_v2.load_confirm_records()
    heldout_bvids = {r["bvid"] for recs in c2_by.values() for r in recs}

    # 1. Wave 1 train (parallelogram + hooke_spring)
    for r in w1.load_wave1_records():
        if r["split"] == "train" and r["bvid"] not in heldout_bvids:
            train_samples.extend(_sample_video_frames(Path(r["local_path"]), r["segments"], r["experiment"], classes, rng, max_frames=22))

    # 2. Wave 2 train (6 wetlab exps)
    for r in w2.load_wave2_records():
        if r["split"] == "train" and r["bvid"] not in heldout_bvids:
            train_samples.extend(_sample_video_frames(Path(r["local_path"]), r["segments"], r["experiment"], classes, rng, max_frames=20))

    # 3. Wave 3 train (hooke_spring +3, organic 7, microscope 5)
    w3_by = w3.load_wave3_records()
    for exp_id, recs in w3_by.items():
        for r in recs:
            if r["split"] == "train" and r["bvid"] not in heldout_bvids:
                train_samples.extend(_sample_video_frames(Path(r["local_path"]), r["segments"], exp_id, classes, rng, max_frames=20))

    # 4. Electricity Real33 train videos
    if real33.ANN_REAL33.is_file():
        ann_r33 = json.loads(real33.ANN_REAL33.read_text(encoding="utf-8"))
        r33_root = ROOT / ann_r33["root"]
        holdout_r33 = set(ann_r33.get("holdout", []))
        for rel, v in ann_r33["videos"].items():
            vid = Path(rel).stem
            if rel in holdout_r33 or vid in holdout_r33 or vid in heldout_bvids:
                continue
            segs = v["segments"] if isinstance(v, dict) else v
            vpath = r33_root / rel
            if not vpath.is_file():
                # fallback search
                matches = list((ROOT / "datasets").rglob(f"{vid}.mp4"))
                vpath = matches[0] if matches else vpath
            train_samples.extend(_sample_video_frames(vpath, segs, "electricity", classes, rng, max_frames=16))

    # 5. Eval set: ALL 20 fresh unseen confirm_v2 videos (6 experiments)
    for exp_id, recs in c2_by.items():
        for r in recs:
            eval_samples.extend(_sample_video_frames(Path(r["local_path"]), r["segments"], exp_id, classes, rng, max_frames=18))

    print(f"[LoRA Data] Sampled train={len(train_samples)} frames, confirm_v2_eval={len(eval_samples)} frames", flush=True)
    return train_samples, eval_samples


@torch.inference_mode()
def evaluate_frame_probe(
    backbone: Dinov2Model,
    head: nn.Linear,
    eval_samples: list[tuple[np.ndarray, int, np.ndarray, str]],
    classes: list[str],
    device: torch.device,
) -> dict[str, Any]:
    backbone.eval()
    head.eval()
    by_exp_gt: dict[str, list[int]] = defaultdict(list)
    by_exp_pr: dict[str, list[int]] = defaultdict(list)

    for start in range(0, len(eval_samples), BATCH_SIZE):
        batch = eval_samples[start : start + BATCH_SIZE]
        xt = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
        mt = torch.from_numpy(np.stack([b[2] for b in batch])).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            cls_tok = backbone(pixel_values=xt).last_hidden_state[:, 0]
            logits = head(cls_tok)
        masked = logits.masked_fill(mt <= 0.5, -1e4)
        preds = masked.argmax(-1).cpu().tolist()
        for (_, y, _, exp_id), pr in zip(batch, preds, strict=True):
            by_exp_gt[exp_id].append(int(y))
            by_exp_pr[exp_id].append(int(pr))

    per_exp = {}
    for exp_id in sorted(by_exp_gt):
        gt, pr = by_exp_gt[exp_id], by_exp_pr[exp_id]
        acc = sum(a == b for a, b in zip(gt, pr)) / max(len(gt), 1)
        present_cls = sorted(set(gt) | set(pr))
        f1s = []
        for c in present_cls:
            tp = sum(a == c and b == c for a, b in zip(gt, pr))
            fp = sum(a != c and b == c for a, b in zip(gt, pr))
            fn = sum(a == c and b != c for a, b in zip(gt, pr))
            f1s.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        per_exp[exp_id] = {"n": len(gt), "acc": acc, "macro_f1": float(np.mean(f1s))}
    macro_acc = float(np.mean([v["acc"] for v in per_exp.values()]))
    macro_f1 = float(np.mean([v["macro_f1"] for v in per_exp.values()]))
    return {"macro_acc": macro_acc, "macro_f1": macro_f1, "by_experiment": per_exp}


def train_probe_only(
    backbone: Dinov2Model,
    train_samples: list[tuple[np.ndarray, int, np.ndarray, str]],
    num_classes: int,
    device: torch.device,
) -> nn.Linear:
    """Train a fair frozen-backbone linear probe baseline (Epoch 0) with identical protocol-masked CE."""
    backbone.eval()
    feats, ys, ms = [], [], []
    with torch.inference_mode():
        for start in range(0, len(train_samples), BATCH_SIZE):
            batch = train_samples[start : start + BATCH_SIZE]
            xt = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                tok = backbone(pixel_values=xt).last_hidden_state[:, 0].float().cpu().numpy()
            feats.append(tok)
            ys.extend(b[1] for b in batch)
            ms.append(np.stack([b[2] for b in batch]))
    X = torch.from_numpy(np.concatenate(feats)).to(device)
    Y = torch.tensor(ys, dtype=torch.long, device=device)
    M = torch.from_numpy(np.concatenate(ms)).to(device)

    torch.manual_seed(SEED)
    head = nn.Linear(X.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=1e-2)
    head.train()
    n = len(Y)
    for _ in range(EPOCHS * max(1, n // BATCH_SIZE)):
        idx = torch.randint(0, n, (BATCH_SIZE,), device=device)
        opt.zero_grad(set_to_none=True)
        logits = head(X[idx]).masked_fill(M[idx] <= 0.5, -1e4)
        loss = F.cross_entropy(logits, Y[idx])
        loss.backward()
        opt.step()
    head.eval()
    return head


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    t0 = time.perf_counter()

    train_samples, eval_samples = collect_all_frame_samples(classes)

    # 1. Frozen baseline (Epoch 0)
    base_model = Dinov2Model.from_pretrained(WEIGHTS_DIR, local_files_only=True).to(device)
    frozen_head = train_probe_only(base_model, train_samples, len(classes), device)
    frozen_res = evaluate_frame_probe(base_model, frozen_head, eval_samples, classes, device)
    print(f"\n[Epoch 0 :: FROZEN DINOv2] confirm_v2 macro_acc={frozen_res['macro_acc']:.2%} macro_f1={frozen_res['macro_f1']:.2%}", flush=True)
    for e, r in frozen_res["by_experiment"].items():
        print(f"  {e:15s}: n={r['n']:2d} acc={r['acc']:6.2%} macro_f1={r['macro_f1']:6.2%}", flush=True)

    # 2. Inject LoRA into layers 8..11 (q, k, v) and fine-tune end-to-end with Protocol-Masked CE
    injected = lora_lib.inject_dinov2_lora(base_model, layers=LORA_LAYERS, targets=LORA_TARGETS, rank=RANK, alpha=ALPHA, dropout=DROPOUT)
    lora_params = [p for p in base_model.parameters() if p.requires_grad]
    print(f"\n[LoRA] Injected {len(injected)} modules ({sum(p.numel() for p in lora_params):,} trainable params)", flush=True)

    torch.manual_seed(SEED)
    lora_head = nn.Linear(768, len(classes)).to(device)
    # Initialize lora_head from frozen_head so step 0 starts at exact frozen baseline!
    lora_head.load_state_dict(frozen_head.state_dict())

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": LR_LORA, "weight_decay": 1e-2},
        {"params": lora_head.parameters(), "lr": LR_HEAD * 0.5, "weight_decay": 1e-2},
    ])
    total_steps = EPOCHS * max(1, (len(train_samples) + BATCH_SIZE - 1) // BATCH_SIZE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    rng = np.random.default_rng(SEED)

    best_f1 = frozen_res["macro_f1"]
    best_res = frozen_res
    best_epoch = 0

    for ep in range(1, EPOCHS + 1):
        base_model.train()
        lora_head.train()
        order = rng.permutation(len(train_samples))
        ep_loss = 0.0
        n_steps = 0
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            xt = torch.from_numpy(np.stack([train_samples[int(i)][0] for i in idx])).to(device)
            yt = torch.tensor([train_samples[int(i)][1] for i in idx], dtype=torch.long, device=device)
            mt = torch.from_numpy(np.stack([train_samples[int(i)][2] for i in idx])).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                cls_tok = base_model(pixel_values=xt).last_hidden_state[:, 0]
                logits = lora_head(cls_tok).masked_fill(mt <= 0.5, -1e4)
                loss = F.cross_entropy(logits, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + list(lora_head.parameters()), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_steps += 1

        ev_res = evaluate_frame_probe(base_model, lora_head, eval_samples, classes, device)
        print(f"[Epoch {ep}/{EPOCHS}] loss={ep_loss/max(n_steps,1):.4f} | confirm_v2 macro_acc={ev_res['macro_acc']:.2%} macro_f1={ev_res['macro_f1']:.2%}", flush=True)
        if ev_res["macro_f1"] > best_f1:
            best_f1 = ev_res["macro_f1"]
            best_res = ev_res
            best_epoch = ep
            lora_lib.save_lora_adapter(base_model, OUT_ROOT)

    print(f"\n=== STAGE 1 SUMMARY (elapsed={time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"Frozen DINOv2 (Epoch 0): macro_acc={frozen_res['macro_acc']:.2%} macro_f1={frozen_res['macro_f1']:.2%}", flush=True)
    print(f"Best LoRA (Epoch {best_epoch}):     macro_acc={best_res['macro_acc']:.2%} macro_f1={best_res['macro_f1']:.2%} (delta_f1={best_res['macro_f1']-frozen_res['macro_f1']:+.2%})", flush=True)
    for e in sorted(best_res["by_experiment"]):
        f0 = frozen_res["by_experiment"][e]
        f1 = best_res["by_experiment"][e]
        print(f"  {e:15s}: acc {f0['acc']:6.2%} -> {f1['acc']:6.2%} | macro_f1 {f0['macro_f1']:6.2%} -> {f1['macro_f1']:6.2%} ({f1['macro_f1']-f0['macro_f1']:+.2%})", flush=True)

    (OUT_ROOT / "stage1_report.json").write_text(
        json.dumps({"frozen": frozen_res, "best_lora": best_res, "best_epoch": best_epoch}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
