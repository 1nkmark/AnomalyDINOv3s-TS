# Trainable AnomalyDINO Distill

This directory contains a trainable deployment variant of the current braid
AnomalyDINO pipeline:

```text
frozen DINOv3 teacher (training only)
    -> lightweight patch student
    -> capped normal memory bank
    -> exact GPU L2 nearest-neighbour score
```

The deployed model is the student. DINOv3 is never loaded during production
inference, and the memory bank is capped by configuration so that different
product styles have a predictable scoring cost.

This is a **trainable AnomalyDINO variant**, not the original training-free
method. Training uses normal (`label=normal`) images only. Defect images are
reserved for validation and test evaluation.

## Layout

- `src/`: teacher adapter, lightweight student, deterministic splits and GPU scoring.
- `scripts/train_student.py`: distil the frozen DINOv3 teacher into the student.
- `scripts/infer_benchmark.py`: build the capped bank, calibrate a validation threshold, evaluate and benchmark.
- `docs/phase1-distill-commands.md`: server commands for the braid phase1 data.

The code intentionally reuses the existing AnomalyDINO `manifest.jsonl` format,
so it can consume `/data/jch/datasets/braid_defect/processed/anomalydino/phase1/phase1_sampleN`.

