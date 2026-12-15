#!/usr/bin/env bash
# Production Paper 1 Stage A launcher (default: WebShop, exact CORD Table 8 hyperparameters).
# Runs one arm per invocation:
#   bash scripts/run_stage_a.sh skillsd_base [output_dir]
#   bash scripts/run_stage_a.sh skillsd_cord [output_dir]
#   bash scripts/run_stage_a.sh skillsd_code [output_dir]
# Optional: set TASK=alfworld to run ALFWorld instead of WebShop.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <skillsd_base|skillsd_cord|skillsd_code> [output_dir]" >&2
  exit 1
fi

METHOD="$1"
TASK="${TASK:-webshop}"
OUT_DIR="${2:-outputs/stage_a_${TASK}_${METHOD}}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
GPUS="${GPUS:-8}"
TP="${TP:-2}"
MICRO_BS="${MICRO_BS:-4}"
LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.6}"
LOGGER="${LOGGER:-console}"

exec python -m cord.launch train \
  --task "${TASK}" \
  --method "${METHOD}" \
  --model "${MODEL}" \
  --gpus "${GPUS}" \
  --tensor-parallel "${TP}" \
  --micro-batch-size "${MICRO_BS}" \
  --logprob-micro-batch-size "${LOGPROB_MICRO_BS}" \
  --steps 150 \
  --save-freq 60 \
  --test-freq 5 \
  --train-batch-size 16 \
  --val-batch-size 128 \
  --rollout-n 8 \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --logger "${LOGGER}" \
  --project-name code-opd-stage-a \
  --experiment-name "${TASK}-${METHOD}" \
  --output-dir "${OUT_DIR}"
