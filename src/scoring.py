"""Exact GPU L2 scoring with an explicit maximum bank size."""

from __future__ import annotations

import math

import numpy as np
import torch


class CappedTorchL2Index:
    def __init__(self, bank: torch.Tensor, *, device: str | torch.device, query_chunk_size: int = 256) -> None:
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("CappedTorchL2Index requires CUDA")
        if bank.ndim != 2 or bank.shape[0] == 0:
            raise ValueError(f"Expected non-empty bank [N,D], got {tuple(bank.shape)}")
        self.bank = bank.detach().to(self.device, dtype=torch.float32).contiguous()
        self.bank_t = self.bank.t().contiguous()
        self.bank_squared = (self.bank * self.bank).sum(dim=1, keepdim=True).t().contiguous()
        self.query_chunk_size = max(1, int(query_chunk_size))
        self.ntotal = int(self.bank.shape[0])

    def search(self, query: torch.Tensor, k: int = 1) -> torch.Tensor:
        query = query.to(self.device, dtype=torch.float32)
        k = max(1, min(int(k), self.ntotal))
        chunks = []
        for start in range(0, query.shape[0], self.query_chunk_size):
            q = query[start:start + self.query_chunk_size]
            distances = ((q * q).sum(dim=1, keepdim=True) + self.bank_squared - 2.0 * q @ self.bank_t).clamp_min_(0.0)
            chunks.append(torch.topk(distances, k, dim=1, largest=False, sorted=True).values)
        return torch.cat(chunks, dim=0)


def top_fraction_score(nearest: torch.Tensor, fraction: float = 0.01) -> float:
    values = nearest.reshape(-1)
    count = max(1, math.ceil(values.numel() * fraction))
    return float(torch.topk(values, count, largest=True).values.mean().item())


def compact_patch_bank(features: torch.Tensor, max_bank_patches: int | None) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected [images, patches, dim], got {tuple(features.shape)}")
    bank = features.reshape(-1, features.shape[-1])
    if max_bank_patches is None or max_bank_patches <= 0 or bank.shape[0] <= max_bank_patches:
        return bank.contiguous()
    indices = torch.linspace(0, bank.shape[0] - 1, int(max_bank_patches), device=bank.device).long()
    return bank.index_select(0, indices).contiguous()

