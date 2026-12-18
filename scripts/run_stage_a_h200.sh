#!/usr/bin/env bash
# Turnkey 8x H200 (141GB NVLink) Stage A pipeline for CoDe-OPD (default: WebShop).
#
# Runs, evaluates (500 goals x 4 passes), verifies deliverables, and bundles
# lightweight logs/metrics for immediate analysis.
#
# Default arms (Wave 1, strictly aligned official CORD TP=2 profile):
#   ARMS="pure_grpo skillsd_cord skillsd_code_local skillsd_code_causal"
# To run EP-RSI dynamic dual-loop arm:
#   RSI_SUMMARIZER_API_BASE=http://127.0.0.1:8000/v1 ARMS="ep_rsi" bash scripts/run_stage_a_h200.sh
#
# Optional environment overrides:
#   MODEL=/path/to/Qwen2.5-3B-Instruct   (default: Qwen/Qwen2.5-3B-Instruct)
#   HF_ENDPOINT=https://hf-mirror.com    (for Mainland China servers)
#   TASK=webshop                         (or TASK=alfworld)
#   OUT_ROOT=outputs/h200_stage_a_webshop
#   SKIP_EVAL=0                          (set 1 to skip 500-goal final eval)
#   AUTO_SETUP_WEBSHOP=1                 (auto-build WebShop index if missing)
#   EXPORT_HF=1                          (merge Step 60 & 150 FSDP shards into ~6GB HF bf16 safetensors)
#   MODELSCOPE_API_TOKEN=...             (if set, auto-upload bundle + HF checkpoints to private ModelScope repo)
#   MODELSCOPE_REPO=user/CoDe-OPD-StageA-WebShop
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

# --- Official CORD Table 8 hardware profile (strictly aligned TP=2, MICRO_BS=4) ---
export TASK="${TASK:-webshop}"
export MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export ARMS="${ARMS:-pure_grpo skillsd_cord skillsd_code_local skillsd_code_causal}"
export GPUS="${GPUS:-8}"
export TP="${TP:-2}"
export MICRO_BS="${MICRO_BS:-4}"
export LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-4}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.6}"
export SEED="${SEED:-0}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export STEPS="${STEPS:-150}"
export LOGGER="${LOGGER:-console}"
export OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/h200_stage_a_tp2_${TASK}_s${SEED}}"
SKIP_EVAL="${SKIP_EVAL:-0}"
AUTO_SETUP_WEBSHOP="${AUTO_SETUP_WEBSHOP:-1}"
EXPORT_HF="${EXPORT_HF:-1}"
EXPORT_STEPS="${EXPORT_STEPS:-60 150}"
MODELSCOPE_REPO="${MODELSCOPE_REPO:-}"

# Keep Hopper NVLink enabled; disable CUDA cumem pool conflicts.
# Note: VLLM_USE_V1 / VLLM_ATTENTION_BACKEND are auto-configured by cord/launch.py per installed vLLM version.
unset NCCL_IB_DISABLE NCCL_P2P_DISABLE
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib/jvm" ]]; then
  export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
fi
if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -z "${MODELSCOPE_REPO}" ]]; then
  echo "ERROR: MODELSCOPE_API_TOKEN is set but MODELSCOPE_REPO is empty (e.g. export MODELSCOPE_REPO='user/CoDe-OPD-StageA-WebShop')." >&2
  exit 1
fi

echo "============================================================"
echo " CoDe-OPD Stage A — 8x H200 (141GB NVLink) Pipeline"
echo "============================================================"
echo "TASK             : ${TASK}"
echo "ARMS             : ${ARMS}"
echo "MODEL            : ${MODEL}"
echo "GPUS / TP        : ${GPUS} / ${TP}"
echo "MICRO / LOGPROB  : ${MICRO_BS} / ${LOGPROB_MICRO_BS}"
echo "GPU_MEM_UTIL     : ${GPU_MEM_UTIL}"
echo "SEED / SAVE_FREQ : ${SEED} / ${SAVE_FREQ}"
echo "OUT_ROOT         : ${OUT_ROOT}"
echo "============================================================"

# 1. GPU, disk, and runtime dependency preflight
echo ""
echo "[Preflight 1/4] Checking GPUs, disk space (>=190 GiB free), and runtime packages..."
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader
GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [[ "${GPU_COUNT}" -lt "${GPUS}" ]]; then
  echo "ERROR: Requested GPUS=${GPUS}, but only ${GPU_COUNT} GPUs visible." >&2
  exit 1
fi
mkdir -p "${OUT_ROOT}"
FREE_GIB="$(df -BG --output=avail "${OUT_ROOT}" | tail -n 1 | tr -dc '0-9')"
echo "Free disk on ${OUT_ROOT}: ${FREE_GIB} GiB"
if [[ "${FREE_GIB}" -lt 190 ]]; then
  echo "ERROR: Need >=190 GiB free disk on ${OUT_ROOT} (64 GiB reserve + 5 checkpoints + HF exports), found ${FREE_GIB} GiB. Point OUT_ROOT to a larger disk." >&2
  exit 1
fi
python - << 'PYEOF'
import importlib, os, shutil, sys
req = ["torch", "vllm", "transformers", "flash_attn", "ray"]
if os.environ.get("TASK", "webshop") == "webshop":
    req += ["pyserini", "spacy"]
if os.environ.get("MODELSCOPE_API_TOKEN", "").strip():
    req += ["modelscope"]
missing = []
for mod in req:
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{mod} ({exc})")
if os.environ.get("TASK", "webshop") == "webshop":
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except Exception as exc:
        missing.append(f"en_core_web_sm ({exc})")
    if not shutil.which("java"):
        missing.append("java (not found on PATH)")
if missing:
    print("ERROR: Missing runtime dependencies — run 'bash scripts/setup_env_h200.sh' first:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)
print("All required Python/Java dependencies verified.")
PYEOF

# 2. Benchmark asset preflight
echo ""
echo "[Preflight 2/4] Checking ${TASK} assets..."
if [[ "${TASK}" == "webshop" ]]; then
  export WEBSHOP_DATA="${WEBSHOP_DATA:-${REPO_ROOT}/data/webshop}"
  export WEBSHOP_INDEX="${WEBSHOP_INDEX:-${WEBSHOP_DATA}/indexes}"
  if [[ ! -f "${WEBSHOP_DATA}/items_shuffle_1000.json" || ! -f "${WEBSHOP_DATA}/index_manifest.json" || ! -d "${WEBSHOP_INDEX}" ]]; then
    if [[ "${AUTO_SETUP_WEBSHOP}" == "1" ]]; then
      echo "WebShop assets not found at ${WEBSHOP_DATA}; running scripts/setup_webshop.sh..."
      bash scripts/setup_webshop.sh --directory "${WEBSHOP_DATA}"
    else
      echo "ERROR: Missing WEBSHOP_DATA=${WEBSHOP_DATA} or WEBSHOP_INDEX=${WEBSHOP_INDEX}." >&2
      exit 1
    fi
  fi
  echo "Verified WEBSHOP_DATA=${WEBSHOP_DATA} | WEBSHOP_INDEX=${WEBSHOP_INDEX}"
elif [[ "${TASK}" == "alfworld" ]]; then
  export ALFWORLD_DATA="${ALFWORLD_DATA:-${REPO_ROOT}/data/alfworld}"
  if [[ ! -d "${ALFWORLD_DATA}/json_2.1.1/train" ]]; then
    echo "ERROR: Missing ALFWORLD_DATA=${ALFWORLD_DATA}. Run bash scripts/setup_alfworld.sh first." >&2
    exit 1
  fi
  echo "Verified ALFWORLD_DATA=${ALFWORLD_DATA}"
fi

# 3. CoDe & EP-RSI unit tests on H200 PyTorch/CUDA stack
echo ""
echo "[Preflight 3/4] Running CoDe (v1+v2) & EP-RSI unit tests..."
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python tests/test_code_projection.py
if [[ -f "tests/test_ep_rsi_evolver.py" ]]; then
  PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" python tests/test_ep_rsi_evolver.py
fi

echo ""
echo "[Preflight 4/4] All preflight checks passed. Starting Stage A training..."

BUNDLE="${OUT_ROOT}/stage_a_h200_${TASK}_tp2_s${SEED}_summary_bundle.tar.gz"
HF_ROOT="${OUT_ROOT}/hf_checkpoints"

# 4. Run each arm: train -> 500-goal 4-pass eval -> verify -> immediate per-arm HF export & ModelScope upload
for method in ${ARMS}; do
  ARM_DIR="${OUT_ROOT}/${method}"
  echo ""
  echo "============================================================"
  echo " >>> [TRAIN] ${TASK} | ${method} (seed=${SEED}, TP=${TP}) -> ${ARM_DIR}"
  echo "============================================================"
  bash scripts/run_stage_a.sh "${method}" "${ARM_DIR}"

  if [[ "${SKIP_EVAL}" != "1" ]]; then
    echo ""
    echo "============================================================"
    echo " >>> [EVAL] ${TASK} | ${method} (global_step_${STEPS}, 4 passes)"
    echo "============================================================"
    bash scripts/evaluate.sh \
      --task "${TASK}" \
      --method "${method}" \
      --model "${MODEL}" \
      --gpus "${GPUS}" \
      --tensor-parallel "${TP}" \
      --micro-batch-size "${MICRO_BS}" \
      --logprob-micro-batch-size "${LOGPROB_MICRO_BS}" \
      --gpu-memory-utilization "${GPU_MEM_UTIL}" \
      --seed "${SEED}" \
      --output-dir "${ARM_DIR}" \
      --checkpoint "${ARM_DIR}/checkpoints/global_step_${STEPS}"
  fi

  echo ""
  echo ">>> [VERIFY] Checking deliverables for ${method}..."
  python scripts/verify_deliverables.py "${ARM_DIR}" \
    --method "${method}" \
    --gpus "${GPUS}" \
    --steps "${STEPS}"

  echo ""
  echo ">>> [ARCHIVE] Packaging updated summary bundle after ${method}..."
  (
    cd "${OUT_ROOT}"
    find . -maxdepth 6 \( \
      -name "metrics.jsonl" -o \
      -name "summary.json" -o \
      -name "per_pass.json" -o \
      -name "config.json" -o \
      -name "command.txt" -o \
      -name "provenance.json" -o \
      -name "run.log" -o \
      -name "skills_step_*.json" \
    \) -print0 | tar --null -czf "${BUNDLE}" --files-from=-
  )
  ls -lh "${BUNDLE}"

  if [[ "${EXPORT_HF}" == "1" ]]; then
    mkdir -p "${HF_ROOT}"
    for step in ${EXPORT_STEPS}; do
      ACTOR_DIR="${ARM_DIR}/checkpoints/global_step_${step}/actor"
      OUT_HF_DIR="${HF_ROOT}/${TASK}_${method}_s${SEED}_step_${step}"
      if [[ -d "${ACTOR_DIR}" && ! -f "${OUT_HF_DIR}/config.json" ]]; then
        python scripts/export_hf_and_upload.py merge \
          --actor-dir "${ACTOR_DIR}" \
          --out-dir "${OUT_HF_DIR}"
      fi
    done
  fi

  if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -n "${MODELSCOPE_REPO}" ]]; then
    echo ""
    echo ">>> [UPLOAD] Immediately uploading ${method} bundle & HF checkpoints to ModelScope: ${MODELSCOPE_REPO}..."
    UPLOAD_ARGS=(--repo-id "${MODELSCOPE_REPO}" --bundle "${BUNDLE}")
    if [[ -d "${HF_ROOT}" ]]; then
      UPLOAD_ARGS+=(--hf-root "${HF_ROOT}")
    fi
    python scripts/export_hf_and_upload.py upload "${UPLOAD_ARGS[@]}"
  fi
done

echo ""
echo "============================================================"
echo " ALL 8x H200 STAGE A RUNS COMPLETED & VERIFIED!"
echo " Lightweight bundle: ${BUNDLE}"
echo " FSDP checkpoints  : ${OUT_ROOT}/*/checkpoints/global_step_{60,150}"
if [[ "${EXPORT_HF}" == "1" ]]; then
  echo " HF bf16 exports   : ${HF_ROOT}"
fi
if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -n "${MODELSCOPE_REPO}" ]]; then
  echo " ModelScope repo   : https://modelscope.cn/models/${MODELSCOPE_REPO}"
fi
echo "============================================================"
