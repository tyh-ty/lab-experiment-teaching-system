"""Pure-PyTorch top-layer LoRA fine-tuning pipeline for offline DINOv2-base.

Zero `peft` dependency, strictly offline (`local_files_only=True` from `weights/dinov2-base`).
Injects LoRA into `encoder.layer[10..11].attention.attention.{query,key,value}` (rank=8, alpha=16, dropout=0.05).

Outputs to `output/dinov2-lora-20261126/`:
- adapter.safetensors
- adapter_config.json
- report.json  (Epoch 0 frozen baseline vs LoRA A/B comparison)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.utils.data import DataLoader, TensorDataset
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

from extract_hand_features import crop_square, fill_boxes

WEIGHTS_DIR = ROOT / "weights" / "dinov2-base"
SPLIT_CSV = ROOT / "output" / "dataset-audit-20261102-claude" / "split.csv"
BOXES_DIR = ROOT / "output" / "hand-crop-20261102" / "boxes"
DEFAULT_OUT_DIR = ROOT / "output" / "dinov2-lora-20261126"

ACTIONS = [
    "background", "handle_equipment", "pour_transfer", "drip_titrate", "stir_mix", "filter", "heat", "weigh",
    "read_instrument", "adjust_instrument", "microscope_operate", "write_record", "observe_result", "ph_paper",
    "solid_handling", "fine_tools", "chromatography", "tlc", "measure_length", "measure_diameter",
    "release_timing", "observe_timing", "pull_scale", "hang_weight", "wire_connect", "insert_pin",
]
WEAK_ACTIONS = ("wire_connect", "pull_scale", "heat", "weigh")
CONFUSION_PAIR = ("drip_titrate", "pour_transfer")

MEAN = np.asarray([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], np.float32)[:, None, None]

DEFAULT_LORA_LAYERS = (10, 11)
DEFAULT_LORA_TARGETS = ("query", "key", "value")


# ============================================================
# Pure-PyTorch LoRA primitives (zero peft dependency)
# ============================================================
class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around a frozen nn.Linear layer (zero-init B => exact identity at step 0)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        dtype = base_layer.weight.dtype
        device = base_layer.weight.device

        self.lora_A = nn.Parameter(torch.empty((self.rank, in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.rank), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling


def inject_dinov2_lora(
    model: Dinov2Model,
    *,
    layers: Iterable[int] = DEFAULT_LORA_LAYERS,
    targets: Iterable[str] = DEFAULT_LORA_TARGETS,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
) -> list[str]:
    """Freeze base DINOv2 and inject LoRALinear into encoder.layer[i].attention.attention.{q,k,v}."""
    for param in model.parameters():
        param.requires_grad_(False)

    layer_list = [int(i) for i in layers]
    target_list = list(targets)
    injected: list[str] = []

    for layer_idx in layer_list:
        attn = model.encoder.layer[layer_idx].attention.attention
        for name in target_list:
            module = getattr(attn, name)
            if isinstance(module, LoRALinear):
                lora_mod = module
            elif isinstance(module, nn.Linear):
                lora_mod = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
                setattr(attn, name, lora_mod)
            else:
                raise TypeError(f"Expected nn.Linear at layer {layer_idx}.{name}, got {type(module)}")
            lora_mod.lora_A.requires_grad_(True)
            lora_mod.lora_B.requires_grad_(True)
            injected.append(f"encoder.layer.{layer_idx}.attention.attention.{name}")

    model._lora_config = {
        "layers": layer_list,
        "targets": target_list,
        "rank": int(rank),
        "alpha": float(alpha),
        "dropout": float(dropout),
        "injected_modules": injected,
    }
    return injected


def save_lora_adapter(
    model: Dinov2Model,
    output_dir: str | Path,
    *,
    extra_config: dict | None = None,
) -> tuple[Path, Path]:
    """Save only LoRA weights (`adapter.safetensors`) and metadata (`adapter_config.json`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lora_state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            lora_state[f"{name}.lora_A"] = module.lora_A.detach().cpu().contiguous()
            lora_state[f"{name}.lora_B"] = module.lora_B.detach().cpu().contiguous()

    if not lora_state:
        raise ValueError("No LoRALinear modules found in model; call inject_dinov2_lora first")

    weights_path = out_dir / "adapter.safetensors"
    config_path = out_dir / "adapter_config.json"
    safetensors_save_file(lora_state, str(weights_path))

    cfg = dict(getattr(model, "_lora_config", {}))
    cfg.setdefault("layers", list(DEFAULT_LORA_LAYERS))
    cfg.setdefault("targets", list(DEFAULT_LORA_TARGETS))
    cfg.setdefault("rank", 8)
    cfg.setdefault("alpha", 16.0)
    cfg.setdefault("dropout", 0.05)
    cfg["base_model"] = "weights/dinov2-base"
    cfg["tensor_count"] = len(lora_state)
    cfg["param_count"] = int(sum(t.numel() for t in lora_state.values()))
    if extra_config:
        cfg.update(extra_config)
    config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return weights_path, config_path


def load_dinov2_lora(model: Dinov2Model, adapter_path: str | Path) -> dict:
    """Load saved LoRA adapter directory (or adapter.safetensors file) into a Dinov2Model."""
    path = Path(adapter_path)
    if path.is_file():
        weights_path = path
        config_path = path.parent / "adapter_config.json"
    else:
        weights_path = path / "adapter.safetensors"
        config_path = path / "adapter_config.json"

    if not weights_path.exists():
        raise FileNotFoundError(f"LoRA adapter weights not found: {weights_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"LoRA adapter config not found: {config_path}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    inject_dinov2_lora(
        model,
        layers=cfg.get("layers", DEFAULT_LORA_LAYERS),
        targets=cfg.get("targets", DEFAULT_LORA_TARGETS),
        rank=int(cfg.get("rank", 8)),
        alpha=float(cfg.get("alpha", 16.0)),
        dropout=float(cfg.get("dropout", 0.05)),
    )

    state = safetensors_load_file(str(weights_path))
    modules = dict(model.named_modules())
    loaded_keys: set[str] = set()
    for key, tensor in state.items():
        if key.endswith(".lora_A"):
            mod_name, attr = key[: -len(".lora_A")], "lora_A"
        elif key.endswith(".lora_B"):
            mod_name, attr = key[: -len(".lora_B")], "lora_B"
        else:
            raise ValueError(f"Unexpected tensor key in LoRA adapter: {key}")
        mod = modules.get(mod_name)
        if not isinstance(mod, LoRALinear):
            raise KeyError(f"Target LoRALinear module not found: {mod_name}")
        param = getattr(mod, attr)
        with torch.no_grad():
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        loaded_keys.add(key)

    expected = {
        f"{name}.{attr}"
        for name, m in model.named_modules()
        if isinstance(m, LoRALinear)
        for attr in ("lora_A", "lora_B")
    }
    if loaded_keys != expected:
        raise ValueError(f"LoRA adapter key mismatch: missing={expected - loaded_keys}, extra={loaded_keys - expected}")
    return cfg


# ============================================================
# Dataset loading (strictly source-disjoint via split.csv)
# ============================================================
def _load_all_segments() -> dict[str, list[tuple[float, float, int]]]:
    """Load action time segments (start_s, end_s, action_idx) keyed by video_id."""
    seg_map: dict[str, list[tuple[float, float, int]]] = {}
    action_to_idx = {a: i for i, a in enumerate(ACTIONS)}

    # 1. public-videos-20261031.json
    pub_path = ROOT / "ml/annotations/public-videos-20261031.json"
    if pub_path.exists():
        pub = json.loads(pub_path.read_text(encoding="utf-8"))
        for rel, segs in pub["videos"].items():
            vid = Path(rel).name
            seg_map[vid] = [(float(s), float(e), action_to_idx[a]) for s, e, a in segs if a in action_to_idx]

    # 2. universal-actions-20261031.json
    uni_path = ROOT / "ml/annotations/universal-actions-20261031.json"
    if uni_path.exists():
        uni = json.loads(uni_path.read_text(encoding="utf-8"))
        for rel, segs in uni["videos"].items():
            vid = Path(rel).name
            seg_map[vid] = [(float(s), float(e), action_to_idx[a]) for s, e, a in segs if a in action_to_idx]

    # 3. real-lab-20261026.json
    real_path = ROOT / "ml/annotations/real-lab-20261026.json"
    real_to_action = {
        "background": "background", "weighing": "weigh", "liquid_stirring": "stir_mix", "heating": "heat",
        "filtration": "filter", "ph_paper": "ph_paper", "solid_handling": "solid_handling",
        "pipette": "drip_titrate", "fine_tools": "fine_tools", "microscope": "microscope_operate",
        "screen_imaging": "observe_result", "chromatography_column": "chromatography", "tlc_plate": "tlc",
    }
    if real_path.exists():
        real_lab = json.loads(real_path.read_text(encoding="utf-8"))
        for s in real_lab["segments"]:
            vid = s["video_id"]
            mapped = real_to_action.get(s["label"])
            if mapped in action_to_idx:
                seg_map.setdefault(vid, []).append((float(s["start_s"]), float(s["end_s"]), action_to_idx[mapped]))

    # 4. datasets/ops-public/*/action_segments.csv
    ops_actions = [
        "weigh", "stir_mix", "heat", "filter", "ph_paper",
        "solid_handling", "drip_titrate", "fine_tools", "microscope_operate", "observe_result",
    ]
    ops_dir = ROOT / "datasets/ops-public"
    if ops_dir.exists():
        for d in sorted(ops_dir.iterdir()):
            seg_csv = d / "action_segments.csv"
            if seg_csv.exists():
                with seg_csv.open(encoding="utf-8-sig") as f:
                    segs = []
                    for row in csv.DictReader(f):
                        slot = int(row["slot_index"])
                        if 0 <= slot < len(ops_actions):
                            segs.append((float(row["start_s"]), float(row["end_s"]), action_to_idx[ops_actions[slot]]))
                    seg_map[d.name] = segs

    # 5. datasets/simple-pendulum/*/action_segments.csv
    pend_map = {
        "setup_or_other": "handle_equipment",
        "measure_length": "measure_length",
        "measure_diameter": "measure_diameter",
        "release_pendulum": "release_timing",
        "observe_swing_and_time": "observe_timing",
        "record_or_calc": "write_record",
    }
    pend_dir = ROOT / "datasets/simple-pendulum"
    if pend_dir.exists():
        for d in sorted(pend_dir.iterdir()):
            seg_csv = d / "action_segments.csv"
            if seg_csv.exists():
                with seg_csv.open(encoding="utf-8-sig") as f:
                    segs = []
                    for row in csv.DictReader(f):
                        lbl = row.get("label") or row.get("action") or ""
                        mapped = pend_map.get(lbl)
                        if mapped in action_to_idx:
                            segs.append((float(row["start_s"]), float(row["end_s"]), action_to_idx[mapped]))
                    if segs:
                        seg_map[d.name] = segs

    return seg_map


def _collect_hand_crop_samples(
    split_csv: Path,
    boxes_dir: Path,
    *,
    max_train_per_class: int,
    max_eval_per_class: int,
    seed: int,
) -> tuple[list[tuple[Path, np.ndarray, int]], list[tuple[Path, np.ndarray, int]], dict]:
    """Collect (frame_path, box, label) samples strictly obeying source-disjoint split.csv."""
    with split_csv.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    train_sources = {r["source"] for r in rows if r["split"] == "train"}
    eval_sources = {r["source"] for r in rows if r["split"] == "heldout" and r["independent"] == "yes"}
    overlap = train_sources & eval_sources
    if overlap:
        raise ValueError(f"Source leakage between train and heldout: {sorted(overlap)}")

    seg_map = _load_all_segments()
    train_by_cls: dict[int, list[tuple[Path, np.ndarray, int]]] = {}
    eval_by_cls: dict[int, list[tuple[Path, np.ndarray, int]]] = {}

    for row in rows:
        vid = row["video_id"]
        split = row["split"]
        if split == "heldout" and row["independent"] != "yes":
            continue
        frames_dir_str = row.get("frames_dir", "").strip()
        if not frames_dir_str:
            continue
        frames_dir = Path(frames_dir_str)
        box_path = boxes_dir / f"{vid}.npy"
        if not frames_dir.exists() or not box_path.exists():
            continue
        segs = seg_map.get(vid)
        if not segs:
            continue

        frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
        if not frame_paths:
            continue
        boxes = fill_boxes(np.load(box_path))
        n = min(len(frame_paths), len(boxes))
        bucket = train_by_cls if split == "train" else eval_by_cls

        # Stride 2 frames (0.4s at 5fps) to avoid adjacent near-duplicate frames
        for idx in range(0, n, 2):
            if not np.isfinite(boxes[idx, 0]):
                continue
            t_sec = idx / 5.0
            label = None
            for s, e, cls_id in segs:
                if s <= t_sec <= e:
                    label = cls_id
                    break
            if label is None:
                continue
            bucket.setdefault(label, []).append((frame_paths[idx], boxes[idx].astype(np.float32), label))

    rng = np.random.default_rng(seed)
    shared_classes = sorted(set(train_by_cls) & set(eval_by_cls))
    priority_ids = {ACTIONS.index(a) for a in (*CONFUSION_PAIR, *WEAK_ACTIONS)}

    def subsample(
        by_cls: dict[int, list[tuple[Path, np.ndarray, int]]],
        cap: int,
    ) -> list[tuple[Path, np.ndarray, int]]:
        chosen: list[tuple[Path, np.ndarray, int]] = []
        for cls_id in shared_classes:
            items = by_cls[cls_id]
            cls_cap = int(cap * 1.5) if cls_id in priority_ids else cap
            if len(items) > cls_cap:
                idxs = rng.choice(len(items), size=cls_cap, replace=False)
                chosen.extend(items[i] for i in sorted(idxs.tolist()))
            else:
                chosen.extend(items)
        rng.shuffle(chosen)
        return chosen

    train_samples = subsample(train_by_cls, max_train_per_class)
    eval_samples = subsample(eval_by_cls, max_eval_per_class)
    info = {
        "train_sources": len(train_sources),
        "eval_sources": len(eval_sources),
        "source_overlap": 0,
        "active_classes": [ACTIONS[c] for c in shared_classes],
        "train_frames": len(train_samples),
        "eval_frames": len(eval_samples),
    }
    return train_samples, eval_samples, info


def _load_crops_tensor(samples: list[tuple[Path, np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Load and ImageNet-normalize 224x224 hand crops into float32[N, 3, 224, 224]."""
    def _one(item: tuple[Path, np.ndarray, int]) -> tuple[np.ndarray, int]:
        path, box, label = item
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Unreadable image: {path}")
        crop = crop_square(img, box)  # [-1, 1] CHW float32
        norm = ((crop * 0.5 + 0.5) - MEAN) / STD
        return norm.astype(np.float32), label

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_one, samples))
    xs = np.stack([r[0] for r in results], axis=0)
    ys = np.asarray([r[1] for r in results], dtype=np.int64)
    return xs, ys


def _extract_cls_features(
    model: Dinov2Model,
    x_np: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    feats: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x_np), batch_size):
            batch = torch.from_numpy(x_np[start : start + batch_size]).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                cls = model(pixel_values=batch).last_hidden_state[:, 0]
            feats.append(cls.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    active_ids: list[int],
) -> dict:
    acc = float((y_true == y_pred).mean())
    f1s: list[float] = []
    per_class: dict[str, dict[str, float | int]] = {}
    for cid in active_ids:
        tp = int(((y_true == cid) & (y_pred == cid)).sum())
        fp = int(((y_true != cid) & (y_pred == cid)).sum())
        fn = int(((y_true == cid) & (y_pred != cid)).sum())
        if tp + fn == 0:
            continue
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        f1s.append(f1)
        per_class[ACTIONS[cid]] = {
            "support": int(tp + fn),
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
        }

    weak_recall = {
        name: per_class[name]["recall"]
        for name in WEAK_ACTIONS
        if name in per_class
    }

    drip_id = ACTIONS.index("drip_titrate")
    pour_id = ACTIONS.index("pour_transfer")
    drip_mask = y_true == drip_id
    pour_mask = y_true == pour_id
    drip_as_pour = int((drip_mask & (y_pred == pour_id)).sum())
    pour_as_drip = int((pour_mask & (y_pred == drip_id)).sum())
    drip_n = int(drip_mask.sum())
    pour_n = int(pour_mask.sum())

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "weak_class_recall": weak_recall,
        "weak_class_mean_recall": round(float(np.mean(list(weak_recall.values()))) if weak_recall else 0.0, 4),
        "confusion_pair": {
            "drip_titrate_support": drip_n,
            "pour_transfer_support": pour_n,
            "drip_as_pour_count": drip_as_pour,
            "drip_as_pour_rate": round(drip_as_pour / max(drip_n, 1), 4),
            "pour_as_drip_count": pour_as_drip,
            "pour_as_drip_rate": round(pour_as_drip / max(pour_n, 1), 4),
            "bidirectional_errors": int(drip_as_pour + pour_as_drip),
            "bidirectional_rate": round((drip_as_pour + pour_as_drip) / max(drip_n + pour_n, 1), 4),
        },
        "per_class": per_class,
    }


def _build_class_weights(y_train: np.ndarray, num_classes: int, active_ids: list[int]) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = np.zeros(num_classes, dtype=np.float32)
    for cid in active_ids:
        weights[cid] = 1.0 / math.sqrt(max(float(counts[cid]), 1.0))
    # Extra emphasis on weak actions and confusion pair
    for name in WEAK_ACTIONS:
        cid = ACTIONS.index(name)
        if weights[cid] > 0:
            weights[cid] *= 1.35
    for name in CONFUSION_PAIR:
        cid = ACTIONS.index(name)
        if weights[cid] > 0:
            weights[cid] *= 1.40
    mean_w = weights[active_ids].mean()
    if mean_w > 0:
        weights[active_ids] /= mean_w
    return torch.from_numpy(weights)


def _confusion_pair_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    drip_id: int,
    pour_id: int,
) -> torch.Tensor:
    """Explicit margin penalty separating drip_titrate and pour_transfer logits."""
    loss = logits.new_tensor(0.0)
    count = 0
    drip_mask = targets == drip_id
    if drip_mask.any():
        # Push logit(drip) > logit(pour) + margin
        loss = loss + F.softplus(logits[drip_mask, pour_id] - logits[drip_mask, drip_id] + 1.0).mean()
        count += 1
    pour_mask = targets == pour_id
    if pour_mask.any():
        loss = loss + F.softplus(logits[pour_mask, drip_id] - logits[pour_mask, pour_id] + 1.0).mean()
        count += 1
    return loss / max(count, 1)


def _fit_linear_head(
    z_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: torch.Tensor,
    device: torch.device,
    *,
    epochs: int = 60,
    lr: float = 5e-3,
) -> nn.Linear:
    head = nn.Linear(z_train.shape[1], len(ACTIONS)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    cw = class_weights.to(device)
    drip_id = ACTIONS.index("drip_titrate")
    pour_id = ACTIONS.index("pour_transfer")

    z_t = torch.from_numpy(z_train).to(device)
    y_t = torch.from_numpy(y_train).to(device)
    head.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = head(z_t)
        loss = F.cross_entropy(logits, y_t, weight=cw) + 0.5 * _confusion_pair_loss(logits, y_t, drip_id, pour_id)
        loss.backward()
        opt.step()
    return head


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=SPLIT_CSV)
    parser.add_argument("--boxes", type=Path, default=BOXES_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--pair-weight", type=float, default=0.6)
    parser.add_argument("--anchor-weight", type=float, default=0.25)
    parser.add_argument("--max-train-per-class", type=int, default=56)
    parser.add_argument("--max-eval-per-class", type=int, default=44)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples, eval_samples, ds_info = _collect_hand_crop_samples(
        args.split,
        args.boxes,
        max_train_per_class=args.max_train_per_class,
        max_eval_per_class=args.max_eval_per_class,
        seed=args.seed,
    )
    print(
        f"[DINOv2-LoRA] device={device} train={len(train_samples)} eval={len(eval_samples)} "
        f"classes={len(ds_info['active_classes'])} (sources: {ds_info['train_sources']} vs {ds_info['eval_sources']})",
        flush=True,
    )

    x_train, y_train = _load_crops_tensor(train_samples)
    x_eval, y_eval = _load_crops_tensor(eval_samples)
    active_ids = sorted(set(y_train.tolist()) & set(y_eval.tolist()))
    class_weights = _build_class_weights(y_train, len(ACTIONS), active_ids)

    # Load frozen DINOv2 strictly offline
    model = Dinov2Model.from_pretrained(WEIGHTS_DIR, local_files_only=True).to(device)
    model.eval()

    # Epoch 0: Frozen baseline features + linear head
    z_train_frozen = _extract_cls_features(model, x_train, device, batch_size=64)
    z_eval_frozen = _extract_cls_features(model, x_eval, device, batch_size=64)
    head = _fit_linear_head(z_train_frozen, y_train, class_weights, device)

    head.eval()
    with torch.inference_mode():
        base_preds = head(torch.from_numpy(z_eval_frozen).to(device)).argmax(dim=1).cpu().numpy()
    baseline_metrics = _compute_metrics(y_eval, base_preds, active_ids)
    print(
        f"[Epoch 0 Frozen] acc={baseline_metrics['accuracy']:.4f} "
        f"macro_f1={baseline_metrics['macro_f1']:.4f} "
        f"weak_recall={baseline_metrics['weak_class_mean_recall']:.4f} "
        f"drip<->pour_err={baseline_metrics['confusion_pair']['bidirectional_errors']}",
        flush=True,
    )

    # Inject LoRA into top 2 layers (10, 11) q/k/v
    injected = inject_dinov2_lora(
        model,
        layers=DEFAULT_LORA_LAYERS,
        targets=DEFAULT_LORA_TARGETS,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
    )
    lora_params = [p for p in model.parameters() if p.requires_grad]
    trainable_lora_count = sum(p.numel() for p in lora_params)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 1e-2},
            {"params": head.parameters(), "lr": args.lr * 2.0, "weight_decay": 1e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    cw_dev = class_weights.to(device)
    drip_id = ACTIONS.index("drip_titrate")
    pour_id = ACTIONS.index("pour_transfer")

    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
        torch.from_numpy(z_train_frozen),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        total_loss = 0.0
        for bx, by, bz_ref in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            bz_ref = bz_ref.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                cls = model(pixel_values=bx).last_hidden_state[:, 0]
                logits = head(cls)
                ce_loss = F.cross_entropy(logits, by, weight=cw_dev)
                pair_loss = _confusion_pair_loss(logits, by, drip_id, pour_id)
                anchor_loss = (1.0 - F.cosine_similarity(cls.float(), bz_ref.float(), dim=-1)).mean()
                loss = ce_loss + args.pair_weight * pair_loss + args.anchor_weight * anchor_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
        scheduler.step()
        avg_loss = total_loss / max(len(y_train), 1)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4)})
        print(f"  [LoRA] epoch {epoch}/{args.epochs} loss={avg_loss:.4f}", flush=True)

    # Evaluate LoRA fine-tuned model on identical heldout set
    z_eval_lora = _extract_cls_features(model, x_eval, device, batch_size=64)
    head.eval()
    with torch.inference_mode():
        lora_preds = head(torch.from_numpy(z_eval_lora).to(device)).argmax(dim=1).cpu().numpy()
    lora_metrics = _compute_metrics(y_eval, lora_preds, active_ids)

    # Save LoRA adapter (only adapter.safetensors + adapter_config.json)
    weights_path, config_path = save_lora_adapter(
        model,
        args.output,
        extra_config={
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "epochs": args.epochs,
        },
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "elapsed_seconds": elapsed_s,
        "lora_config": {
            "layers": list(DEFAULT_LORA_LAYERS),
            "targets": list(DEFAULT_LORA_TARGETS),
            "rank": args.rank,
            "alpha": args.alpha,
            "dropout": args.dropout,
            "injected_modules": injected,
            "trainable_lora_params": int(trainable_lora_count),
            "adapter_file": str(weights_path),
            "adapter_config_file": str(config_path),
        },
        "dataset": ds_info,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "pair_weight": args.pair_weight,
            "anchor_weight": args.anchor_weight,
            "history": history,
        },
        "epoch0_frozen_baseline": baseline_metrics,
        "lora_finetuned": lora_metrics,
        "delta": {
            "accuracy": round(lora_metrics["accuracy"] - baseline_metrics["accuracy"], 4),
            "macro_f1": round(lora_metrics["macro_f1"] - baseline_metrics["macro_f1"], 4),
            "weak_class_mean_recall": round(
                lora_metrics["weak_class_mean_recall"] - baseline_metrics["weak_class_mean_recall"], 4
            ),
            "drip_pour_bidirectional_errors": int(
                lora_metrics["confusion_pair"]["bidirectional_errors"]
                - baseline_metrics["confusion_pair"]["bidirectional_errors"]
            ),
        },
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DINOv2-LoRA] DONE in {elapsed_s}s | "
        f"acc: {baseline_metrics['accuracy']:.4f} -> {lora_metrics['accuracy']:.4f} | "
        f"macro_f1: {baseline_metrics['macro_f1']:.4f} -> {lora_metrics['macro_f1']:.4f} | "
        f"weak_recall: {baseline_metrics['weak_class_mean_recall']:.4f} -> {lora_metrics['weak_class_mean_recall']:.4f} | "
        f"drip<->pour_err: {baseline_metrics['confusion_pair']['bidirectional_errors']} -> "
        f"{lora_metrics['confusion_pair']['bidirectional_errors']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
