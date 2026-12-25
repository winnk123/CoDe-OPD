#!/usr/bin/env bash
# Fast 4x RTX 4090D (24GB) smoke test for Conditional OPSD (Cov-OPSD) & Pure OPSD baselines.
#
# Strictly respects 4090D shared-node discipline:
#   - Defaults to GPUs 0,1,2,3 ONLY (never touches GPUs 6-7).
#   - Uses TMPDIR on NVMe (/home/nvme02/zcy12333/tmp when present) instead of rootfs.
#   - Caps OMP_NUM_THREADS=4, MKL_NUM_THREADS=4 and uses offload + eager mode for 24GB VRAM safety.
#
# Examples:
#   # Dry-run all smoke arms without GPUs:
#   DRY_RUN=1 bash scripts/smoke_test_cov_opsd_4090.sh
#
#   # Run 2-step smoke test on 4x 4090D (WebShop default):
#   bash scripts/smoke_test_cov_opsd_4090.sh
#
#   # Run on ALFWorld instead:
#   TASK=alfworld bash scripts/smoke_test_cov_opsd_4090.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

TASK="${TASK:-webshop}"
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
GPUS="${GPUS:-4}"
TP="${TP:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
ARMS="${ARMS:-pure_opsd skillsd_base cov_opsd_adaptive cov_opsd_partial cov_opsd_fixed}"
STEPS="${STEPS:-2}"
DRY_RUN="${DRY_RUN:-0}"
if [[ "${TASK}" == "webshop" ]]; then
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-4608}"
else
  MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
fi
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/smoke_cov_opsd_${TASK}_$(date +%Y%m%d_%H%M%S)}"

# Keep temporary files off rootfs on 4090D servers.
if [[ -z "${TMPDIR:-}" ]]; then
  if [[ -d "/home/nvme02/zcy12333" ]]; then
    export TMPDIR="/home/nvme02/zcy12333/tmp"
  else
    export TMPDIR="${OUT_ROOT}/.tmp"
  fi
fi
if [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${TMPDIR}" "${OUT_ROOT}"
fi

export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
# 4090D NCCL & vLLM stability settings.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib/jvm" ]]; then
  export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
fi

echo "============================================================"
echo " Cov-OPSD Fast 4090D Smoke Test"
echo "============================================================"
echo "TASK                 : ${TASK}"
echo "MODEL                : ${MODEL}"
echo "CUDA_VISIBLE_DEVICES : ${CUDA_VISIBLE_DEVICES} (GPUS=${GPUS}, TP=${TP})"
echo "ARMS                 : ${ARMS}"
echo "STEPS / TMPDIR       : ${STEPS} / ${TMPDIR}"
echo "OUT_ROOT             : ${OUT_ROOT}"
echo "DRY_RUN              : ${DRY_RUN}"
echo "============================================================"

if [[ "${DRY_RUN}" != "1" && -f "tests/test_cov_opsd.py" ]]; then
  echo ""
  echo ">>> [0/2] Running unit tests (tests/test_cov_opsd.py)..."
  PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m pytest -q tests/test_cov_opsd.py
fi

for method in ${ARMS}; do
  ARM_OUT="${OUT_ROOT}/${method}"
  echo ""
  echo ">>> Running smoke arm: ${TASK} | ${method}"

  LAUNCH_ARGS=(
    --task "${TASK}"
    --method "${method}"
    --model "${MODEL}"
    --gpus "${GPUS}"
    --tensor-parallel "${TP}"
    --micro-batch-size 1
    --logprob-micro-batch-size 2
    --steps "${STEPS}"
    --save-freq "${STEPS}"
    --test-freq "${STEPS}"
    --train-batch-size 4
    --val-batch-size 4
    --mini-batch-size 16
    --max-steps 4
    --rollout-n 2
    --gpu-memory-utilization 0.55
    --max-model-len "${MAX_MODEL_LEN}"
    --param-offload
    --optimizer-offload
    --enforce-eager
    --no-val-before-train
    --logger console
    --project-name cov-opsd-4090-smoke
    --experiment-name "smoke-${TASK}-${method}"
    --output-dir "${ARM_OUT}"
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    "${PYTHON_BIN}" -m cord.launch train "${LAUNCH_ARGS[@]}" --dry-run
    continue
  fi

  "${PYTHON_BIN}" -m cord.launch train "${LAUNCH_ARGS[@]}"

  # Verify finite metrics & Cov-OPSD telemetry keys immediately after each smoke arm.
  "${PYTHON_BIN}" - "${ARM_OUT}" "${method}" "${STEPS}" << 'PYEOF'
import json, math, sys
from pathlib import Path

arm_out = Path(sys.argv[1])
method = sys.argv[2]
expected_steps = int(sys.argv[3])
runs = sorted((arm_out / "runs").glob("train-*"))
assert runs, f"No train-* run dir found under {arm_out}"
metrics_file = runs[-1] / "metrics.jsonl"
assert metrics_file.is_file(), f"Missing {metrics_file}"
rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
train_rows = [r for r in rows if r.get("step", 0) >= 1]
assert len(train_rows) >= expected_steps, f"Expected >= {expected_steps} steps, got {len(train_rows)}"
for r in rows:
    for k, v in r.items():
        if isinstance(v, (int, float)) and not math.isfinite(v):
            raise AssertionError(f"Non-finite metric {k}={v} at step={r.get('step')}")
if method.startswith("cov_opsd") or method == "pure_cov_opsd":
    for k in ("actor/cov_opsd_alpha", "actor/cov_opsd_dec_count"):
        assert k in train_rows[-1], f"Missing expected Cov-OPSD metric {k} in {metrics_file}"
print(f"[OK] Verified smoke arm '{method}': {len(train_rows)} finite steps in {metrics_file}")
PYEOF
done

echo ""
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "=== COV-OPSD 4090D SMOKE DRY-RUN PASSED ==="
else
  echo "=== ALL COV-OPSD 4090D SMOKE ARMS PASSED ==="
fi
