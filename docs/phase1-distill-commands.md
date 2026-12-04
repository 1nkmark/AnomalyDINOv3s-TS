# Trainable AnomalyDINO Distill: command template

This route uses a frozen DINOv3 teacher only during training, a lightweight
student for deployment, and a capped normal memory bank with exact GPU L2
scoring. It is a trainable AnomalyDINO variant, not the original
training-free method.

## 1. Runtime variables

Set these values for the target machine. Keep machine-specific paths out of
public source control.

```bash
export PROJECT_ROOT=/path/to/anomalydino_distill
export PYTHON=/path/to/python
export MANIFEST=/path/to/manifest.jsonl
export TEACHER_PATH=/path/to/local/dinov3
export CHECKPOINT=/path/to/student.pt
export GPU_ID=0
```

The deployment wrapper `server_run.sh` uses `GPU_ID` to expose exactly one
physical GPU and then records the same ID with `--gpu-id`.

## 2. Train the student

Training reads normal records only. The DINOv3 teacher is frozen.

```bash
ANOMALYDINO_GPU=${GPU_ID} ${PROJECT_ROOT}/server_run.sh \
  ${PROJECT_ROOT}/scripts/train_student.py \
  --manifest ${MANIFEST} \
  --teacher-path ${TEACHER_PATH} \
  --output-checkpoint ${CHECKPOINT} \
  --input-height 448 --input-width 1024 --embedding-dim 128 \
  --epochs 20 --batch-size 4 --learning-rate 0.0001 --num-workers 0 \
  --gpu-id ${GPU_ID}
```

## 3. Calibrate, infer and benchmark

The validation split selects the threshold; the test split is reserved for the
reported metrics.

```bash
ANOMALYDINO_GPU=${GPU_ID} ${PROJECT_ROOT}/server_run.sh \
  ${PROJECT_ROOT}/scripts/infer_benchmark.py \
  --manifest ${MANIFEST} \
  --checkpoint ${CHECKPOINT} \
  --output-dir /path/to/results \
  --input-height 448 --input-width 1024 --calibration-stride 5 \
  --max-bank-images 128 --max-bank-patches 131072 \
  --top-fraction 0.01 --validation-normal-fraction 0.5 \
  --validation-defect-fraction 0.3 --query-chunk-size 256 \
  --warmup-frames 50 --measured-frames 500 --gpu-id ${GPU_ID}
```

## 4. Memory-bank policy

`--max-bank-patches` is a hard upper bound for GPU nearest-neighbour
scoring. It limits the worst-case scoring workload across product styles;
input resolution and student width still affect encoding latency. Validate
accuracy after changing the cap.
