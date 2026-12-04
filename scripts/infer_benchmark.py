#!/usr/bin/env python3
"""Evaluate and benchmark the student with a capped GPU memory bank."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_manifest, split_records  # noqa: E402
from src.scoring import CappedTorchL2Index, compact_patch_bank, top_fraction_score  # noqa: E402
from src.student import StudentPatchEncoder  # noqa: E402


def classification(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    positive = labels == 1
    tp = int(np.sum(pred & positive))
    fp = int(np.sum(pred & ~positive))
    tn = int(np.sum(~pred & ~positive))
    fn = int(np.sum(~pred & positive))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"accuracy": float(np.mean(pred == labels)), "precision": precision, "defect_recall": recall,
            "f1": f1, "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn}


def validation_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    best = None
    for threshold in np.unique(scores):
        metrics = classification(labels, scores, float(threshold))
        key = (metrics["f1"], metrics["accuracy"], metrics["defect_recall"], -float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    if best is None:
        raise ValueError("Validation set is empty")
    return best[1], best[2]


def score_records(encoder, index, records, *, top_fraction: float) -> list[dict]:
    rows = []
    for record in records:
        features = encoder.encode_paths([record["output"]], batch_size=1)[0]
        distances = index.search(features, 1)[:, 0]
        rows.append({"path": record["output"], "label": 1 if record["label"] == "defect" else 0,
                     "score": top_fraction_score(distances, top_fraction)})
    return rows


def summary_metrics(rows: list[dict], threshold: float) -> dict:
    labels = np.asarray([row["label"] for row in rows], dtype=np.int32)
    scores = np.asarray([row["score"] for row in rows], dtype=np.float32)
    return classification(labels, scores, threshold)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "score", "prediction"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-height", type=int, default=448)
    parser.add_argument("--input-width", type=int, default=1024)
    parser.add_argument("--calibration-stride", type=int, default=5)
    parser.add_argument("--max-bank-images", type=int, default=64)
    parser.add_argument("--max-bank-patches", type=int, default=131072)
    parser.add_argument("--top-fraction", type=float, default=0.01)
    parser.add_argument("--validation-normal-fraction", type=float, default=0.5)
    parser.add_argument("--validation-defect-fraction", type=float, default=0.3)
    parser.add_argument("--query-chunk-size", type=int, default=256)
    parser.add_argument("--warmup-frames", type=int, default=50)
    parser.add_argument("--measured-frames", type=int, default=500)
    parser.add_argument("--gpu-id", type=int, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Exactly one visible CUDA device is required")

    device = torch.device("cuda")
    records = load_manifest(args.manifest)
    bank_records, validation_records, test_records, split_info = split_records(
        records,
        calibration_stride=args.calibration_stride,
        validation_normal_fraction=args.validation_normal_fraction,
        validation_defect_fraction=args.validation_defect_fraction,
        max_bank_images=args.max_bank_images,
    )
    encoder = StudentPatchEncoder(args.checkpoint, input_height=args.input_height, input_width=args.input_width, device=device)
    bank_features = encoder.encode_paths([row["output"] for row in bank_records], batch_size=1)
    bank = compact_patch_bank(bank_features, args.max_bank_patches)
    index = CappedTorchL2Index(bank, device=device, query_chunk_size=args.query_chunk_size)
    validation_rows = score_records(encoder, index, validation_records, top_fraction=args.top_fraction)
    test_rows = score_records(encoder, index, test_records, top_fraction=args.top_fraction)
    validation_labels = np.asarray([row["label"] for row in validation_rows], dtype=np.int32)
    validation_scores = np.asarray([row["score"] for row in validation_rows], dtype=np.float32)
    threshold, validation_metrics = validation_threshold(validation_labels, validation_scores)
    test_metrics = summary_metrics(test_rows, threshold)
    for row in validation_rows + test_rows:
        row["prediction"] = int(row["score"] >= threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "validation_scores.csv", validation_rows)
    write_csv(args.output_dir / "image_scores.csv", test_rows)
    (args.output_dir / "threshold_calibration.json").write_text(json.dumps({"threshold": threshold, "objective": "f1", "validation": validation_metrics}, indent=2), encoding="utf-8")

    measured = []
    score_times = []
    stream = test_records or validation_records
    for i in range(max(0, args.warmup_frames)):
        features = encoder.encode_paths([stream[i % len(stream)]["output"]], batch_size=1)[0]
        index.search(features, 1)
    for i in range(max(1, args.measured_frames)):
        start = time.perf_counter_ns()
        features = encoder.encode_paths([stream[i % len(stream)]["output"]], batch_size=1)[0]
        torch.cuda.synchronize()
        encoded_done = time.perf_counter_ns()
        index.search(features, 1)
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        measured.append((end - start) / 1e6)
        score_times.append((end - encoded_done) / 1e6)

    benchmark = {"benchmark": "student_capped_gpu_l2", "physical_gpu_id": args.gpu_id,
                 "device": "cuda", "memory_bank_images": len(bank_records),
                 "memory_bank_patches": int(bank.shape[0]), "max_bank_images": args.max_bank_images,
                 "max_bank_patches": args.max_bank_patches, "validation": split_info,
                 "online_latency_ms": {"end_to_end_mean": float(np.mean(measured)),
                                       "end_to_end_p95": float(np.percentile(measured, 95)),
                                       "score_mean": float(np.mean(score_times)),
                                       "fps_from_mean": float(1000.0 / np.mean(measured))},
                 "warmup_frames": args.warmup_frames, "measured_frames": args.measured_frames}
    (args.output_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    summary = {"schema": 1, "checkpoint": str(args.checkpoint), "threshold": threshold,
               "validation_metrics": validation_metrics, "test_metrics": test_metrics,
               "memory_bank_images": len(bank_records), "memory_bank_patches": int(bank.shape[0]),
               "split": split_info}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": summary, "benchmark": benchmark}, indent=2), flush=True)


if __name__ == "__main__":
    main()

