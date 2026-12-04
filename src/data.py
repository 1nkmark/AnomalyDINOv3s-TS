"""Manifest loading, normal-only training data and deterministic bank caps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .student import MEAN, STD


def load_manifest(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_image(path: str | Path, height: int, width: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        array = torch.from_numpy(np.asarray(image, dtype="float32").copy()) / 255.0
    return (array.permute(2, 0, 1) - MEAN[0]) / STD[0]


class NormalImageDataset(Dataset):
    def __init__(self, records: list[dict], height: int, width: int) -> None:
        self.records = sorted((row for row in records if row["label"] == "normal"), key=lambda row: row["source"])
        if not self.records:
            raise ValueError("Training requires at least one normal record")
        self.height = int(height)
        self.width = int(width)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        return load_image(self.records[index]["output"], self.height, self.width)


def split_records(
    records: list[dict],
    *,
    calibration_stride: int = 5,
    validation_normal_fraction: float = 0.5,
    validation_defect_fraction: float = 0.3,
    max_bank_images: int | None = 64,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    normals = sorted((row for row in records if row["label"] == "normal"), key=lambda row: row["source"])
    defects = sorted((row for row in records if row["label"] == "defect"), key=lambda row: row["source"])
    stride = max(2, int(calibration_stride))
    calibration_candidates = normals[::stride]
    bank_candidates = [row for i, row in enumerate(normals) if i % stride != 0]

    def split(items: list[dict], fraction: float) -> tuple[list[dict], list[dict]]:
        if len(items) < 2 or not 0 < fraction < 1:
            raise ValueError("Each validation/test partition needs at least two records")
        count = max(1, min(len(items) - 1, int(round(len(items) * fraction))))
        indices = set(np.linspace(0, len(items) - 1, count, dtype=int).tolist())
        return [row for i, row in enumerate(items) if i in indices], [row for i, row in enumerate(items) if i not in indices]

    validation_normals, test_normals = split(calibration_candidates, validation_normal_fraction)
    validation_defects, test_defects = split(defects, validation_defect_fraction)
    if max_bank_images is not None and max_bank_images > 0 and len(bank_candidates) > max_bank_images:
        positions = np.linspace(0, len(bank_candidates) - 1, max_bank_images, dtype=int).tolist()
        bank_candidates = [bank_candidates[i] for i in positions]
    info = {
        "calibration_stride": stride,
        "max_bank_images": max_bank_images,
        "memory_bank_images": len(bank_candidates),
        "validation_normal_images": len(validation_normals),
        "validation_defect_images": len(validation_defects),
        "test_normal_images": len(test_normals),
        "test_defect_images": len(test_defects),
    }
    return bank_candidates, validation_normals + validation_defects, test_normals + test_defects, info

