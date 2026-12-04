"""Small patch student used during deployment."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class LightweightPatchStudent(nn.Module):
    """Four stride-2 convolutions produce one embedding per 16x16 input patch."""

    def __init__(self, embedding_dim: int = 128, teacher_dim: int = 768) -> None:
        super().__init__()
        if embedding_dim < 8 or teacher_dim < 8:
            raise ValueError("embedding_dim and teacher_dim must be at least 8")
        self.embedding_dim = int(embedding_dim)
        self.teacher_dim = int(teacher_dim)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.embedding = nn.Conv2d(128, self.embedding_dim, 1)
        self.teacher_projection = nn.Linear(self.embedding_dim, self.teacher_dim)

    def forward(self, images: torch.Tensor, *, return_teacher_projection: bool = False):
        feature_map = self.features(images)
        embedding_map = self.embedding(feature_map)
        tokens = embedding_map.flatten(2).transpose(1, 2)
        tokens = F.normalize(tokens, dim=-1)
        if not return_teacher_projection:
            return tokens
        projected = F.normalize(self.teacher_projection(tokens), dim=-1)
        return tokens, projected


class StudentPatchEncoder:
    """Inference wrapper that keeps only the lightweight student on the device."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        input_height: int,
        input_width: int,
        device: str | torch.device,
    ) -> None:
        self.device = torch.device(device)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = payload.get("student_config", {})
        self.embedding_dim = int(config.get("embedding_dim", 128))
        self.teacher_dim = int(config.get("teacher_dim", 768))
        self.model = LightweightPatchStudent(self.embedding_dim, self.teacher_dim).to(self.device)
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.mean = MEAN.to(self.device)
        self.std = STD.to(self.device)

    def _load(self, path: str | Path) -> torch.Tensor:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((self.input_width, self.input_height), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32).copy() / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)

    @torch.inference_mode()
    def encode_paths(self, paths: Sequence[str | Path], *, batch_size: int = 1) -> torch.Tensor:
        if not paths:
            raise ValueError("At least one image path is required")
        outputs = []
        for start in range(0, len(paths), batch_size):
            batch = torch.cat([self._load(path) for path in paths[start:start + batch_size]], dim=0)
            batch = (batch.to(self.device) - self.mean) / self.std
            outputs.append(self.model(batch))
        return torch.cat(outputs, dim=0)

