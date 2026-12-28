#!/usr/bin/env bash
# Turnkey 8x NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7, PCIe 5.0, no NVLink) Launcher for Cov-OPSD.
#
# Hardware characteristics accounted for:
#   - 8 x 96GB GDDR7 (768GB total VRAM), Blackwell sm_120, 1.60 TB/s memory bandwidth/GPU.
#   - PCIe 5.0 x16 interconnect WITHOUT NVLink and typically without InfiniBand:
#       * Preserves NCCL_IB_DISABLE=1 and NCCL_CUMEM_ENABLE=0 (prevents IB probe stalls & CUDA mempool issues).
#       * verl's vllm_rollout_spmd.py already sets disable_custom_all_reduce=True, avoiding PCIe Blackwell
#         custom P2P all-reduce crashes during CUDA graph capture at TP>=2.
#       * If your host enables PCIe ACS and NCCL P2P hangs, override with: NCCL_P2P_DISABLE=1
#   - Default TP=2 strictly aligns with the official CORD Table 8 & 8x H200 protocol.
#     For higher throughput on PCIe-only 3B runs (zero TP all-reduce overhead), you may override with TP=1.
#
# Usage examples:
#   # 1. Dry-run check (no GPUs touched):
#   DRY_RUN=1 bash scripts/run_cov_opsd_pro6000.sh
#
#   # 2. 3B WebShop 3-arm comparison (official TP=2 alignment, ~9-13h/arm):
#   MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
#   ARMS="pure_grpo skillsd_base cov_opsd_fixed cov_opsd_adaptive" \
#   bash scripts/run_cov_opsd_pro6000.sh
#
#   # 3. 3B WebShop throughput mode on PCIe (TP=1, 8 independent vLLM replicas, ~6-8.5h/arm):
#   TP=1 MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
#   ARMS="skillsd_base cov_opsd_fixed cov_opsd_adaptive" \
#   bash scripts/run_cov_opsd_pro6000.sh
#
#   # 4. 2x4-GPU parallel mode (runs 2 arms concurrently on GPUs 0-3 & 4-7, TP=2):
#   PARALLEL_2X4=1 MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
#   ARMS="pure_grpo skillsd_base cov_opsd_fixed cov_opsd_adaptive" \
#   bash scripts/run_cov_opsd_pro6000.sh
#
#   # 5. 7B WebShop or ALFWorld (8x 96GB fits 7B without offload; 2x4 auto-enables offload):
#   TASK=alfworld MODELS_STR="Qwen/Qwen2.5-7B-Instruct" bash scripts/run_cov_opsd_pro6000.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

# --- Preserve PCIe / Blackwell NCCL settings inside run_cov_opsd_h200.sh ---
export KEEP_NCCL_ENV=1
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"

# --- Dedicated RTX PRO 6000 (96GB x 8) output & project defaults ---
export GPUS="${GPUS:-8}"
export PROJECT_NAME="${PROJECT_NAME:-cov-opsd-pro6000}"
export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/pro6000_cov_opsd}"
export BUNDLE_PREFIX="${BUNDLE_PREFIX:-cov_opsd_pro6000}"

# --- 96GB GDDR7 VRAM-tuned per-tier defaults (strictly aligned TP=2 by default) ---
# 3B (num_key_value_heads=2): fits comfortably in 96GB with no offload (both 8-GPU and 2x4).
export TP_3B="${TP_3B:-${TP:-2}}"
export MICRO_BS_3B="${MICRO_BS_3B:-${MICRO_BS:-4}}"
export LOGPROB_MICRO_BS_3B="${LOGPROB_MICRO_BS_3B:-${LOGPROB_MICRO_BS:-8}}"
export GPU_MEM_UTIL_3B="${GPU_MEM_UTIL_3B:-${GPU_MEM_UTIL:-0.55}}"
export PARAM_OFFLOAD_3B="${PARAM_OFFLOAD_3B:-${PARAM_OFFLOAD:-0}}"
export OPTIMIZER_OFFLOAD_3B="${OPTIMIZER_OFFLOAD_3B:-${OPTIMIZER_OFFLOAD:-0}}"

# 7B (num_key_value_heads=4): 8x 96GB fits without offload (48GB FSDP headroom per GPU);
# in PARALLEL_2X4=1 (4 GPUs/arm), run_cov_opsd_h200.sh auto-enables offload unless overridden.
export TP_7B="${TP_7B:-${TP:-2}}"
export MICRO_BS_7B="${MICRO_BS_7B:-${MICRO_BS:-2}}"
export LOGPROB_MICRO_BS_7B="${LOGPROB_MICRO_BS_7B:-${LOGPROB_MICRO_BS:-4}}"
export GPU_MEM_UTIL_7B="${GPU_MEM_UTIL_7B:-${GPU_MEM_UTIL:-0.50}}"

# 14B+: TP=4 + offload required on 96GB cards.
export TP_14B="${TP_14B:-${TP:-4}}"
export MICRO_BS_14B="${MICRO_BS_14B:-${MICRO_BS:-1}}"
export LOGPROB_MICRO_BS_14B="${LOGPROB_MICRO_BS_14B:-${LOGPROB_MICRO_BS:-2}}"
export GPU_MEM_UTIL_14B="${GPU_MEM_UTIL_14B:-${GPU_MEM_UTIL:-0.45}}"
export PARAM_OFFLOAD_14B="${PARAM_OFFLOAD_14B:-${PARAM_OFFLOAD:-1}}"
export OPTIMIZER_OFFLOAD_14B="${OPTIMIZER_OFFLOAD_14B:-${OPTIMIZER_OFFLOAD:-1}}"

# --- Blackwell sm_120 quick PyTorch/CUDA sanity check (skipped in DRY_RUN) ---
if [[ "${DRY_RUN:-0}" != "1" && "${SKIP_PREFLIGHT:-0}" != "1" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
  "${PYTHON_BIN}" - << 'PYEOF'
import sys, torch
if not torch.cuda.is_available():
    print("ERROR: CUDA not available for PyTorch.", file=sys.stderr)
    sys.exit(1)
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
arches = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
print(f"[PRO6000 Check] GPU0={name}, compute_cap=sm_{cap[0]}{cap[1]}, torch={torch.__version__}, cuda={torch.version.cuda}")
if cap[0] >= 12 and arches and not any(("120" in a or "12." in a) for a in arches):
    print(f"ERROR: Blackwell GPU (sm_{cap[0]}{cap[1]}) detected but PyTorch arch list {arches} lacks sm_120. Install torch>=2.8.0+cu128.", file=sys.stderr)
    sys.exit(1)
PYEOF
fi

echo "============================================================"
echo " Cov-OPSD — 8x RTX PRO 6000 Blackwell (96GB, PCIe 5.0) Profile"
echo " NCCL_IB_DISABLE=${NCCL_IB_DISABLE} | NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE} | NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE}"
echo " 3B: TP=${TP_3B} MICRO_BS=${MICRO_BS_3B} LOGPROB_BS=${LOGPROB_MICRO_BS_3B} MEM=${GPU_MEM_UTIL_3B}"
echo " 7B: TP=${TP_7B} MICRO_BS=${MICRO_BS_7B} LOGPROB_BS=${LOGPROB_MICRO_BS_7B} MEM=${GPU_MEM_UTIL_7B}"
echo "============================================================"

exec bash "${REPO_ROOT}/scripts/run_cov_opsd_h200.sh" "$@"
