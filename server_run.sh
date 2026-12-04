#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_ROOT:?Set PROJECT_ROOT to the checked-out project directory}"
: "${PYTHON:?Set PYTHON to the selected Python interpreter}"
: "${ANOMALYDINO_GPU:?Set ANOMALYDINO_GPU to one physical GPU id}"
export CUDA_VISIBLE_DEVICES="${ANOMALYDINO_GPU}"
export PYTHONPATH="${PROJECT_ROOT}"
export PYTHONNOUSERSITE=1 PYTHONUTF8=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "${PYTHON}" "$@"
