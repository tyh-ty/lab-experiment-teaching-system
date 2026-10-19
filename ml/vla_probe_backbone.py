"""Frozen VLM branch loaded strictly from the real SmolVLA checkpoint.

This is a classification feature protocol, not the robot policy forward pass:
single images + a fixed neutral instruction, no robot state or action expert.
We use Transformers' bidirectional prefix forward (including its RoPE) rather
than claim numerical parity with LeRobot's custom attention implementation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_ID = "lerobot/smolvla_base"
MODEL_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
PROMPT = (
    "Observe a simple pendulum physics experiment and identify the visible operation."
)


def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    module.requires_grad_(False)
    return module


def load_prefix_weights(module: nn.Module, path: Path) -> None:
    from safetensors import safe_open

    prefix = "model.vlm_with_expert.vlm.model."
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        state = {
            key.removeprefix(prefix): handle.get_tensor(key)
            for key in handle.keys()  # noqa: SIM118 -- safe_open is not a dict
            if key.startswith(prefix)
        }
    # Strict loading prohibits an accidentally random/untrained backbone.
    module.load_state_dict(state, strict=True)


class FrozenSmolVLABackbone:
    def __init__(
        self, cache_dir: Path, *, device: str = "cuda", offline: bool = False
    ) -> None:
        from huggingface_hub import hf_hub_download, snapshot_download
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.smolvlm.modeling_smolvlm import SmolVLMModel

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable; explicitly select --device cpu to run on CPU"
            )
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        checkpoint = Path(
            hf_hub_download(
                MODEL_ID,
                "model.safetensors",
                revision=MODEL_REVISION,
                cache_dir=str(cache_dir),
                local_files_only=offline,
            )
        )
        config_dir = snapshot_download(
            VLM_ID,
            revision=VLM_REVISION,
            cache_dir=str(cache_dir),
            allow_patterns=["*.json", "*.txt", "*.model"],
            local_files_only=offline,
            max_workers=2,
        )
        config = AutoConfig.from_pretrained(config_dir, local_files_only=True)
        config.text_config.num_hidden_layers = 16
        config._attn_implementation = "sdpa"
        self.model = SmolVLMModel(config)
        load_prefix_weights(self.model, checkpoint)
        freeze_module(self.model)
        self.model.to(device=self.device, dtype=self.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config_dir, local_files_only=True
        )
        self.tokens = self.tokenizer(
            PROMPT, return_tensors="pt", max_length=48, truncation=True
        )["input_ids"].to(self.device)
        self.protocol = {
            "schema": "smolvla-vlm-prefix-bidirectional-v1",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "vlm_config_revision": VLM_REVISION,
            "image_size": 512,
            "prompt": PROMPT,
            "num_vlm_layers": 16,
            "pooling": "image-mean+language-last",
            "dtype": str(self.dtype),
            "action_expert_used": False,
            "robot_state_used": False,
            "trainable_backbone_parameters": 0,
        }

    @torch.inference_mode()
    def encode(self, paths: list[Path]) -> np.ndarray:
        from PIL import Image, ImageOps

        pixels = []
        for path in paths:
            with Image.open(path) as image:
                padded = ImageOps.pad(
                    image.convert("RGB"), (512, 512), method=Image.Resampling.BILINEAR
                )
                pixels.append(
                    np.asarray(padded, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1
                )
        batch = torch.as_tensor(np.stack(pixels), device=self.device, dtype=self.dtype)
        visual = self.model.connector(
            self.model.vision_model(pixel_values=batch).last_hidden_state
        )
        language = self.model.text_model.get_input_embeddings()(self.tokens).expand(
            len(paths), -1, -1
        )
        embeddings = torch.cat((visual, language), dim=1) * math.sqrt(visual.shape[-1])
        # An explicit 4D all-zero additive mask permits bidirectional prefix attention.
        size = embeddings.shape[1]
        mask = torch.zeros(
            (len(paths), 1, size, size), device=self.device, dtype=self.dtype
        )
        positions = torch.arange(size, device=self.device)[None].expand(len(paths), -1)
        hidden = self.model.text_model(
            inputs_embeds=embeddings,
            attention_mask=mask,
            position_ids=positions,
            use_cache=False,
        ).last_hidden_state
        features = torch.cat(
            (hidden[:, : visual.shape[1]].mean(1), hidden[:, -1]), dim=-1
        )
        result = features.float().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Backbone produced nonfinite features")
        return result
