"""Unit tests for pure-PyTorch DINOv2 top-layer LoRA injection, zero-init equivalence, and save/reload parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

from train_dinov2_lora import (
    LoRALinear,
    WEIGHTS_DIR,
    inject_dinov2_lora,
    load_dinov2_lora,
    save_lora_adapter,
)


def test_dinov2_lora_zero_init_equivalence() -> None:
    torch.manual_seed(42)
    model = Dinov2Model.from_pretrained(WEIGHTS_DIR, local_files_only=True).eval()
    x = torch.randn(2, 3, 224, 224)

    with torch.inference_mode():
        base_out = model(pixel_values=x).last_hidden_state[:, 0].clone()

    injected = inject_dinov2_lora(model, layers=(10, 11), rank=8, alpha=16.0, dropout=0.05)
    assert len(injected) == 6
    model.eval()

    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_names) == 12  # 6 modules * (lora_A + lora_B)
    assert all(("layer.10." in n or "layer.11." in n) and (".lora_A" in n or ".lora_B" in n) for n in trainable_names)

    with torch.inference_mode():
        lora_out = model(pixel_values=x).last_hidden_state[:, 0]

    max_diff = float((base_out - lora_out).abs().max().item())
    assert max_diff < 1e-5, f"Zero-init LoRA diverged from frozen DINOv2: max_diff={max_diff}"


def test_dinov2_lora_save_and_reload_consistency(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model_a = Dinov2Model.from_pretrained(WEIGHTS_DIR, local_files_only=True).eval()
    inject_dinov2_lora(model_a, layers=(10, 11), rank=8, alpha=16.0, dropout=0.05)

    # Populate non-zero LoRA weights so adapter actually alters outputs
    with torch.no_grad():
        for m in model_a.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.normal_(mean=0.0, std=0.02)
    model_a.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        out_a = model_a(pixel_values=x).last_hidden_state[:, 0]

    weights_path, config_path = save_lora_adapter(model_a, tmp_path / "adapter")
    assert weights_path.name == "adapter.safetensors" and weights_path.exists()
    assert config_path.name == "adapter_config.json" and config_path.exists()
    # Adapter file should be tiny (< 1 MB) since it stores only LoRA matrices
    assert weights_path.stat().st_size < 1_000_000

    # Reload into a fresh offline DINOv2 instance
    model_b = Dinov2Model.from_pretrained(WEIGHTS_DIR, local_files_only=True).eval()
    cfg = load_dinov2_lora(model_b, tmp_path / "adapter")
    assert cfg["rank"] == 8 and cfg["alpha"] == 16.0
    model_b.eval()

    with torch.inference_mode():
        out_b = model_b(pixel_values=x).last_hidden_state[:, 0]

    max_diff = float((out_a - out_b).abs().max().item())
    assert max_diff < 1e-5, f"Reloaded LoRA output mismatch: max_diff={max_diff}"
