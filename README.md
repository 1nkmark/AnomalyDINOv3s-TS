# Trainable AnomalyDINO Distill

This repository contains a trainable deployment variant of the AnomalyDINO
pipeline:

```text
frozen DINOv3 teacher (training only)
    -> lightweight patch student
    -> capped normal memory bank
    -> exact GPU L2 nearest-neighbour score
```

The deployed model is the student. DINOv3 is used only during distillation,
and the memory bank is capped by configuration so that product styles have a
predictable scoring cost.

This is a **trainable AnomalyDINO variant**, not the original training-free
method. Training uses normal (`label=normal`) images only. Defect images are
reserved for validation and test evaluation.

## Layout

- `src/`: teacher adapter, lightweight student, deterministic splits and GPU scoring.
- `scripts/train_student.py`: distil the frozen DINOv3 teacher into the student.
- `scripts/infer_benchmark.py`: build the capped bank, calibrate a validation threshold, evaluate and benchmark.
- `docs/phase1-distill-commands.md`: portable command templates.

The code reuses the AnomalyDINO `manifest.jsonl` format. Set paths through
your own deployment configuration; no machine-specific paths are required by
the code.
