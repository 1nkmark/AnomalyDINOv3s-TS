#!/usr/bin/env python3
"""Distil a frozen DINOv3 teacher into the lightweight patch student."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import NormalImageDataset, load_manifest  # noqa: E402
from src.student import LightweightPatchStudent  # noqa: E402
from src.teacher import DINOv3Teacher  # noqa: E402


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--teacher-path", type=Path, required=True)
    parser.add_argument("--output-checkpoint", type=Path, required=True)
    parser.add_argument("--input-height", type=positive_int, default=448)
    parser.add_argument("--input-width", type=positive_int, default=1024)
    parser.add_argument("--embedding-dim", type=positive_int, default=128)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gpu-id", type=int, required=True)
    args = parser.parse_args()
    if args.gpu_id < 0:
        parser.error("--gpu-id must be non-negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        parser.error("Training requires CUDA; select a server GPU")
    if torch.cuda.device_count() != 1:
        parser.error(f"Expected one visible GPU, got {torch.cuda.device_count()}")

    records = load_manifest(args.manifest)
    dataset = NormalImageDataset(records, args.input_height, args.input_width)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    teacher = DINOv3Teacher(args.teacher_path, device)
    student = LightweightPatchStudent(args.embedding_dim, teacher.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    output = args.output_checkpoint
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path = output.with_suffix(".jsonl")

    with log_path.open("w", encoding="utf-8") as log:
        global_step = 0
        for epoch in range(1, args.epochs + 1):
            student.train()
            losses = []
            for images in loader:
                images = images.to(device, non_blocking=True)
                with torch.no_grad():
                    teacher_tokens = teacher.encode(images)
                _, projected = student(images, return_teacher_projection=True)
                if projected.shape != teacher_tokens.shape:
                    raise RuntimeError(f"Teacher/student shape mismatch: {projected.shape} vs {teacher_tokens.shape}")
                loss = (1.0 - F.cosine_similarity(projected, teacher_tokens, dim=-1)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                global_step += 1
                losses.append(float(loss.item()))
            row = {"epoch": epoch, "step": global_step, "loss": sum(losses) / max(1, len(losses))}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)

    payload = {
        "schema": 1,
        "student_config": {"embedding_dim": args.embedding_dim, "teacher_dim": teacher.hidden_dim},
        "input_size_hw": [args.input_height, args.input_width],
        "teacher_path": str(args.teacher_path),
        "training_records": len(dataset),
        "epochs": args.epochs,
        "steps": global_step,
        "state_dict": student.state_dict(),
    }
    torch.save(payload, output)
    print(json.dumps({"checkpoint": str(output), "epochs": args.epochs, "steps": global_step}, indent=2), flush=True)


if __name__ == "__main__":
    main()

