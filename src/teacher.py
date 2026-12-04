"""Frozen DINOv3 teacher used only during student distillation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel


def patch_tokens(hidden_state: torch.Tensor, num_register_tokens: int) -> torch.Tensor:
    first_patch = 1 + int(num_register_tokens)
    if hidden_state.ndim != 3 or hidden_state.shape[1] <= first_patch:
        raise ValueError(f"Unexpected teacher hidden state: {tuple(hidden_state.shape)}")
    return hidden_state[:, first_patch:, :]


class DINOv3Teacher:
    """A frozen local Hugging Face DINOv3 model returning normalized patch tokens."""

    def __init__(self, model_path: str | Path, device: str | torch.device) -> None:
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        config = self.model.config
        self.patch_size = int(config.patch_size)
        self.num_register_tokens = int(getattr(config, "num_register_tokens", 0))
        self.hidden_dim = int(getattr(config, "hidden_size"))

    @torch.inference_mode()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        output = self.model(pixel_values=images)
        tokens = patch_tokens(output.last_hidden_state, self.num_register_tokens)
        return F.normalize(tokens, dim=-1)

