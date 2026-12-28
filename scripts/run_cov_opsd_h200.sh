#!/usr/bin/env bash
# Turnkey 2-Model H200 (8-GPU or 4-GPU) Launcher for Conditional OPSD (Cov-OPSD, "Distill the Difference").
#
# Runs both default models (Qwen2.5-3B-Instruct & Qwen2.5-7B-Instruct) across baseline and Cov-OPSD arms
# with model-size-aware hardware configs (TP, micro-batch, GPU mem util, offload) and task-specific configs
# (WebShop or ALFWorld), saving each (model, task) into its own non-overlapping output directory.
#
# Default arms:
#   ARMS="pure_grpo pure_opsd skillsd_base cov_opsd_fixed cov_opsd_adaptive"
#   (Additional supported arms: cov_opsd_partial decision_mask_only pure_cov_opsd skillsd_cord skillsd_code_causal)
#
# Examples:
#   # 1. Dry-run both 3B & 7B across all default arms on WebShop (no GPUs required):
#   DRY_RUN=1 bash scripts/run_cov_opsd_h200.sh
#
#   # 2. Full 8x H200 2-model WebShop suite (default):
#   bash scripts/run_cov_opsd_h200.sh
#
#   # 3. ALFWorld 2-model suite:
#   TASK=alfworld bash scripts/run_cov_opsd_h200.sh
#
#   # 4. Single model or custom local paths:
#   MODELS_STR="/data/models/Qwen2.5-3B-Instruct /data/models/Qwen2.5-7B-Instruct" bash scripts/run_cov_opsd_h200.sh
#
#   # 5. Include fixed & pure Cov-OPSD ablations:
#   ARMS="pure_grpo pure_opsd skillsd_base cov_opsd_adaptive cov_opsd_partial cov_opsd_fixed pure_cov_opsd" bash scripts/run_cov_opsd_h200.sh
#
#   # 6. 2x4-GPU parallel mode on a single 8x H200 node (runs arms in pairs on GPUs 0-3 & 4-7, TP=2, auto-offload for 7B):
#   PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

# --- Task & Arm Selection ---
export TASK="${TASK:-webshop}"
export ARMS="${ARMS:-pure_grpo pure_opsd skillsd_base cov_opsd_fixed cov_opsd_adaptive}"
export NNODES="${NNODES:-1}"
export GPUS="${GPUS:-8}"
export SEED="${SEED:-0}"
export STEPS="${STEPS:-150}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export TEST_FREQ="${TEST_FREQ:-5}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export LOGGER="${LOGGER:-console}"
export PROJECT_NAME="${PROJECT_NAME:-cov-opsd-h200}"
export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/h200_cov_opsd}"

PARALLEL_2X4="${PARALLEL_2X4:-0}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
RESUME_SKIP_DONE="${RESUME_SKIP_DONE:-1}"
AUTO_SETUP_WEBSHOP="${AUTO_SETUP_WEBSHOP:-1}"
EXPORT_HF="${EXPORT_HF:-1}"
EXPORT_STEPS="${EXPORT_STEPS:-60 150}"
MODELSCOPE_REPO="${MODELSCOPE_REPO:-}"

if [[ "${PARALLEL_2X4}" == "1" ]]; then
  if [[ "${NNODES}" -gt 1 ]]; then
    echo "ERROR: PARALLEL_2X4=1 is for single-node 8-GPU splitting; use NNODES=1 with PARALLEL_2X4=1." >&2
    exit 1
  fi
  EFFECTIVE_GPUS=4
  REQUIRED_TOTAL_GPUS=8
else
  EFFECTIVE_GPUS="${GPUS}"
  REQUIRED_TOTAL_GPUS="${GPUS}"
fi
TOTAL_ARM_GPUS=$((EFFECTIVE_GPUS * NNODES))

# --- Two-Model Default Matrix (overrideable via MODELS_STR="modelA modelB") ---
if [[ -n "${MODELS_STR:-}" ]]; then
  # shellcheck disable=SC2206
  MODELS=(${MODELS_STR})
else
  MODELS=("Qwen/Qwen2.5-3B-Instruct" "Qwen/Qwen2.5-7B-Instruct")
fi

# --- Task-Specific Config Defaults (WebShop vs ALFWorld) ---
case "${TASK}" in
  webshop)
    MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-4096}"
    MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-512}"
    ENV_MAX_STEPS="${ENV_MAX_STEPS:-15}"
    MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-64}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
    SKILL_PATH="${SKILL_PATH:-${REPO_ROOT}/skills/webshop}"
    ;;
  alfworld)
    MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-2048}"
    MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-512}"
    ENV_MAX_STEPS="${ENV_MAX_STEPS:-50}"
    MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-256}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
    SKILL_PATH="${SKILL_PATH:-${REPO_ROOT}/skills/alfworld}"
    ;;
  *)
    echo "ERROR: Unsupported TASK='${TASK}'. Supported: webshop, alfworld." >&2
    exit 1
    ;;
esac

# --- Hopper NVLink / NCCL / Java Runtime Setup ---
# Set KEEP_NCCL_ENV=1 (e.g., from PCIe/non-NVLink launchers like run_cov_opsd_pro6000.sh)
# to preserve caller-provided NCCL_IB_DISABLE / NCCL_P2P_DISABLE settings.
if [[ "${KEEP_NCCL_ENV:-0}" != "1" ]]; then
  unset NCCL_IB_DISABLE NCCL_P2P_DISABLE
fi
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib/jvm" ]]; then
  export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
fi
if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -z "${MODELSCOPE_REPO}" ]]; then
  echo "ERROR: MODELSCOPE_API_TOKEN is set but MODELSCOPE_REPO is empty." >&2
  exit 1
fi

sanitize_model_slug() {
  local raw="$1"
  local base
  base="$(basename "${raw%/}")"
  echo "${base}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9._-]+/-/g'
}

resolve_model_profile() {
  local model_name="$1"
  local lower
  lower="$(echo "${model_name}" | tr '[:upper:]' '[:lower:]')"

  if [[ "${lower}" =~ (14b|13b|32b|30b|70b|72b) ]]; then
    M_TIER="14b+"
    M_TP="${TP_14B:-${TP:-4}}"
    M_MICRO_BS="${MICRO_BS_14B:-${MICRO_BS:-1}}"
    M_LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS_14B:-${LOGPROB_MICRO_BS:-2}}"
    M_GPU_MEM_UTIL="${GPU_MEM_UTIL_14B:-${GPU_MEM_UTIL:-0.50}}"
    M_PARAM_OFFLOAD="${PARAM_OFFLOAD_14B:-${PARAM_OFFLOAD:-1}}"
    M_OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD_14B:-${OPTIMIZER_OFFLOAD:-1}}"
    M_LR="${LR_14B:-${LR:-1e-6}}"
    M_KL="${KL_14B:-${KL:-0.01}}"
    M_ARM_GIB=260
  elif [[ "${lower}" =~ (7b|8b|9b) ]]; then
    M_TIER="7b"
    # Qwen2.5-7B has 28 attn heads / 4 kv heads -> TP=2 (4 DP vLLM replicas on 8x H200) or TP=4 both valid.
    M_TP="${TP_7B:-${TP:-2}}"
    M_MICRO_BS="${MICRO_BS_7B:-${MICRO_BS:-2}}"
    M_LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS_7B:-${LOGPROB_MICRO_BS:-2}}"
    M_GPU_MEM_UTIL="${GPU_MEM_UTIL_7B:-${GPU_MEM_UTIL:-0.55}}"
    if [[ "${EFFECTIVE_GPUS}" -le 4 ]]; then
      M_PARAM_OFFLOAD="${PARAM_OFFLOAD_7B:-${PARAM_OFFLOAD:-1}}"
      M_OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD_7B:-${OPTIMIZER_OFFLOAD:-1}}"
    else
      M_PARAM_OFFLOAD="${PARAM_OFFLOAD_7B:-${PARAM_OFFLOAD:-0}}"
      M_OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD_7B:-${OPTIMIZER_OFFLOAD:-0}}"
    fi
    M_LR="${LR_7B:-${LR:-1e-6}}"
    M_KL="${KL_7B:-${KL:-0.01}}"
    M_ARM_GIB=160
  else
    M_TIER="3b"
    # Qwen2.5-3B has 16 attn heads / 2 kv heads -> TP MUST be 1 or 2 (never TP=4).
    M_TP="${TP_3B:-${TP:-2}}"
    M_MICRO_BS="${MICRO_BS_3B:-${MICRO_BS:-4}}"
    M_LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS_3B:-${LOGPROB_MICRO_BS:-4}}"
    M_GPU_MEM_UTIL="${GPU_MEM_UTIL_3B:-${GPU_MEM_UTIL:-0.60}}"
    M_PARAM_OFFLOAD="${PARAM_OFFLOAD_3B:-${PARAM_OFFLOAD:-0}}"
    M_OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD_3B:-${OPTIMIZER_OFFLOAD:-0}}"
    M_LR="${LR_3B:-${LR:-1e-6}}"
    M_KL="${KL_3B:-${KL:-0.01}}"
    M_ARM_GIB=80
  fi

  if (( EFFECTIVE_GPUS % M_TP != 0 )); then
    echo "ERROR: Model '${model_name}' (${M_TIER}): EFFECTIVE_GPUS=${EFFECTIVE_GPUS} is not divisible by TP=${M_TP}." >&2
    exit 1
  fi
  if (( MINI_BATCH_SIZE % (TOTAL_ARM_GPUS * M_MICRO_BS) != 0 )); then
    echo "ERROR: Model '${model_name}' (${M_TIER}): MINI_BATCH_SIZE=${MINI_BATCH_SIZE} not divisible by TOTAL_ARM_GPUS*MICRO_BS=$((TOTAL_ARM_GPUS * M_MICRO_BS))." >&2
    exit 1
  fi
}

echo "============================================================"
echo " Cov-OPSD (Distill the Difference) — 2-Model H200 Pipeline"
echo "============================================================"
echo "TASK             : ${TASK} (prompt=${MAX_PROMPT_LEN}, resp=${MAX_RESPONSE_LEN}, max_steps=${ENV_MAX_STEPS}, mini_bs=${MINI_BATCH_SIZE})"
echo "SKILL_PATH       : ${SKILL_PATH}"
echo "MODELS           : ${MODELS[*]}"
echo "ARMS             : ${ARMS}"
echo "GPUS / PARALLEL  : nnodes=${NNODES}, gpus/node=${EFFECTIVE_GPUS} (total_arm_gpus=${TOTAL_ARM_GPUS}), PARALLEL_2X4=${PARALLEL_2X4}"
echo "SEED / STEPS     : ${SEED} / ${STEPS} (SAVE_FREQ=${SAVE_FREQ})"
echo "EXPORT_HF        : ${EXPORT_HF} (steps: ${EXPORT_STEPS})"
echo "OUT_ROOT_BASE    : ${OUT_ROOT_BASE}"
echo "DRY_RUN          : ${DRY_RUN}"
echo "============================================================"

# Build optional Cov-OPSD hyperparameter overrides if explicitly set in env.
COV_EXTRA_ARGS=()
[[ -n "${COV_OPSD_TAU:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-tau "${COV_OPSD_TAU}")
[[ -n "${COV_OPSD_PARTIAL_BETA:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-partial-beta "${COV_OPSD_PARTIAL_BETA}")
[[ -n "${COV_OPSD_RL_EPS:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-rl-eps "${COV_OPSD_RL_EPS}")
[[ -n "${COV_OPSD_DEC_COEF:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-dec-coef "${COV_OPSD_DEC_COEF}")
[[ -n "${COV_OPSD_OTHER_COEF:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-other-coef "${COV_OPSD_OTHER_COEF}")
[[ -n "${COV_OPSD_TOP_K:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-top-k "${COV_OPSD_TOP_K}")
[[ -n "${COV_OPSD_MAX_DEC:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-max-dec "${COV_OPSD_MAX_DEC}")
[[ -n "${COV_OPSD_TASK_TYPE:-}" ]] && COV_EXTRA_ARGS+=(--cov-opsd-task-type "${COV_OPSD_TASK_TYPE}")

if [[ "${DRY_RUN}" != "1" && "${SKIP_PREFLIGHT}" != "1" ]]; then
  echo ""
  echo "[Preflight 1/4] Checking GPUs, disk space, and runtime packages..."
  nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader
  GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  if [[ "${GPU_COUNT}" -lt "${REQUIRED_TOTAL_GPUS}" ]]; then
    echo "ERROR: Requested ${REQUIRED_TOTAL_GPUS} GPUs (PARALLEL_2X4=${PARALLEL_2X4}), but only ${GPU_COUNT} GPUs visible." >&2
    exit 1
  fi
  if [[ ! -d "${SKILL_PATH}" ]]; then
    echo "ERROR: SKILL_PATH directory does not exist: ${SKILL_PATH}" >&2
    exit 1
  fi
  mkdir -p "${OUT_ROOT_BASE}"
  FREE_GIB="$(df -BG --output=avail "${OUT_ROOT_BASE}" | tail -n 1 | tr -dc '0-9')"
  REQ_GIB=64
  for model_name in "${MODELS[@]}"; do
    resolve_model_profile "${model_name}"
    MODEL_SLUG="$(sanitize_model_slug "${model_name}")"
    MODEL_OUT_ROOT="${OUT_ROOT_BASE}/${MODEL_SLUG}_${TASK}_s${SEED}"
    for _arm in ${ARMS}; do
      if [[ "${RESUME_SKIP_DONE}" == "1" ]] && "${PYTHON_BIN}" scripts/verify_deliverables.py "${MODEL_OUT_ROOT}/${_arm}" \
          --method "${_arm}" --gpus "${TOTAL_ARM_GPUS}" --steps "${STEPS}" >/dev/null 2>&1; then
        continue
      fi
      REQ_GIB=$((REQ_GIB + M_ARM_GIB))
    done
  done
  echo "Free disk on ${OUT_ROOT_BASE}: ${FREE_GIB} GiB (estimated required >= ${REQ_GIB} GiB)"
  if [[ "${FREE_GIB}" -lt "${REQ_GIB}" ]]; then
    echo "ERROR: Need >=${REQ_GIB} GiB free disk on ${OUT_ROOT_BASE}, found ${FREE_GIB} GiB. Point OUT_ROOT_BASE to a larger disk or increase SAVE_FREQ." >&2
    exit 1
  fi

  "${PYTHON_BIN}" - << 'PYEOF'
import importlib, os, shutil, sys
req = ["torch", "vllm", "transformers", "flash_attn", "ray", "pytest"]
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

  echo ""
  echo "[Preflight 3/4] Running Cov-OPSD unit tests..."
  if [[ -f "tests/test_cov_opsd.py" ]]; then
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m pytest -q tests/test_cov_opsd.py
  fi

  echo ""
  echo "[Preflight 4/4] All preflight checks passed. Starting 2-model Cov-OPSD suite..."
elif [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${OUT_ROOT_BASE}"
  if [[ "${TASK}" == "webshop" ]]; then
    export WEBSHOP_DATA="${WEBSHOP_DATA:-${REPO_ROOT}/data/webshop}"
    export WEBSHOP_INDEX="${WEBSHOP_INDEX:-${WEBSHOP_DATA}/indexes}"
  elif [[ "${TASK}" == "alfworld" ]]; then
    export ALFWORLD_DATA="${ALFWORLD_DATA:-${REPO_ROOT}/data/alfworld}"
  fi
fi

PID_A=""
PID_B=""
RAY_TMP_A=""
RAY_TMP_B=""
cleanup_parallel() {
  local rc=$?
  if [[ -n "${PID_A}" ]] && kill -0 "${PID_A}" 2>/dev/null; then
    kill "${PID_A}" 2>/dev/null || true
  fi
  if [[ -n "${PID_B}" ]] && kill -0 "${PID_B}" 2>/dev/null; then
    kill "${PID_B}" 2>/dev/null || true
  fi
  [[ -n "${RAY_TMP_A}" ]] && rm -rf "${RAY_TMP_A}" 2>/dev/null || true
  [[ -n "${RAY_TMP_B}" ]] && rm -rf "${RAY_TMP_B}" 2>/dev/null || true
  exit "${rc}"
}
trap cleanup_parallel INT TERM

run_one_arm() {
  local method="$1"
  local slot_tag="${2:-serial}"
  local arm_dir="${MODEL_OUT_ROOT}/${method}"
  local exp_name="${MODEL_SLUG}-${TASK}-${method}-s${SEED}"

  local common_args=(
    --task "${TASK}"
    --method "${method}"
    --model "${model_name}"
    --nnodes "${NNODES}"
    --gpus "${EFFECTIVE_GPUS}"
    --tensor-parallel "${M_TP}"
    --micro-batch-size "${M_MICRO_BS}"
    --logprob-micro-batch-size "${M_LOGPROB_MICRO_BS}"
    --mini-batch-size "${MINI_BATCH_SIZE}"
    --max-prompt-length "${MAX_PROMPT_LEN}"
    --max-response-length "${MAX_RESPONSE_LEN}"
    --max-steps "${ENV_MAX_STEPS}"
    --skills-dir "${SKILL_PATH}"
    --lr "${M_LR}"
    --kl-loss-coef "${M_KL}"
    --gpu-memory-utilization "${M_GPU_MEM_UTIL}"
    --seed "${SEED}"
    --project-name "${PROJECT_NAME}"
    --experiment-name "${exp_name}"
    --output-dir "${arm_dir}"
    ${OFFLOAD_ARGS[@]+"${OFFLOAD_ARGS[@]}"}
    ${COV_EXTRA_ARGS[@]+"${COV_EXTRA_ARGS[@]}"}
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo ""
    echo ">>> [DRY-RUN][${slot_tag}] ${MODEL_SLUG} | ${TASK} | ${method} (GPUS=${EFFECTIVE_GPUS}, TP=${M_TP}, OFFLOAD=${M_PARAM_OFFLOAD}/${M_OPTIMIZER_OFFLOAD})"
    "${PYTHON_BIN}" -m cord.launch train \
      "${common_args[@]}" \
      --steps "${STEPS}" \
      --save-freq "${SAVE_FREQ}" \
      --test-freq "${TEST_FREQ}" \
      --train-batch-size "${TRAIN_BATCH_SIZE}" \
      --val-batch-size "${VAL_BATCH_SIZE}" \
      --rollout-n "${ROLLOUT_N}" \
      --logger "${LOGGER}" \
      --dry-run
    return 0
  fi

  mkdir -p "${MODEL_OUT_ROOT}"
  if [[ "${RESUME_SKIP_DONE}" == "1" ]] && "${PYTHON_BIN}" scripts/verify_deliverables.py "${arm_dir}" \
      --method "${method}" --gpus "${TOTAL_ARM_GPUS}" --steps "${STEPS}" >/dev/null 2>&1; then
    echo ""
    echo ">>> [RESUME][${slot_tag}] ${MODEL_SLUG} | ${method} already completed & verified at ${arm_dir}; skipping."
  else
    echo ""
    echo "============================================================"
    echo " >>> [TRAIN][${slot_tag}] ${MODEL_SLUG} | ${TASK} | ${method} (seed=${SEED}, GPUS=${EFFECTIVE_GPUS}, TP=${M_TP}) -> ${arm_dir}"
    echo "============================================================"
    "${PYTHON_BIN}" -m cord.launch train \
      "${common_args[@]}" \
      --steps "${STEPS}" \
      --save-freq "${SAVE_FREQ}" \
      --test-freq "${TEST_FREQ}" \
      --train-batch-size "${TRAIN_BATCH_SIZE}" \
      --val-batch-size "${VAL_BATCH_SIZE}" \
      --rollout-n "${ROLLOUT_N}" \
      --logger "${LOGGER}"

    if [[ "${SKIP_EVAL}" != "1" ]]; then
      echo ""
      echo "============================================================"
      echo " >>> [EVAL][${slot_tag}] ${MODEL_SLUG} | ${TASK} | ${method} (global_step_${STEPS}, 4 passes)"
      echo "============================================================"
      "${PYTHON_BIN}" -m cord.launch evaluate \
        "${common_args[@]}" \
        --checkpoint "${arm_dir}/checkpoints/global_step_${STEPS}"
    fi

    echo ""
    echo ">>> [VERIFY][${slot_tag}] Checking deliverables for ${MODEL_SLUG} | ${method}..."
    "${PYTHON_BIN}" scripts/verify_deliverables.py "${arm_dir}" \
      --method "${method}" \
      --gpus "${TOTAL_ARM_GPUS}" \
      --steps "${STEPS}"
  fi

  if [[ "${EXPORT_HF}" == "1" ]]; then
    mkdir -p "${HF_ROOT}"
    for step in ${EXPORT_STEPS}; do
      local actor_dir="${arm_dir}/checkpoints/global_step_${step}/actor"
      local out_hf_dir="${HF_ROOT}/${MODEL_SLUG}_${TASK}_${method}_s${SEED}_step_${step}"
      if [[ -d "${actor_dir}" && ! -f "${out_hf_dir}/config.json" ]]; then
        "${PYTHON_BIN}" scripts/export_hf_and_upload.py merge \
          --actor-dir "${actor_dir}" \
          --out-dir "${out_hf_dir}"
      fi
    done
  fi

  _archive_and_upload() {
    echo ""
    echo ">>> [ARCHIVE] Packaging summary bundle for ${MODEL_SLUG} after ${method}..."
    (
      cd "${MODEL_OUT_ROOT}"
      find . -maxdepth 7 \( \
        -name "metrics.jsonl" -o \
        -name "summary.json" -o \
        -name "per_pass.json" -o \
        -name "config.json" -o \
        -name "command.txt" -o \
        -name "provenance.json" -o \
        -name "run.log" -o \
        -path "*/evaluation/traces/*.jsonl" \
      \) -print0 | tar --null -czf "${BUNDLE}.tmp" --files-from=-
      mv -f "${BUNDLE}.tmp" "${BUNDLE}"
    )
    ls -lh "${BUNDLE}"

    if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -n "${MODELSCOPE_REPO}" ]]; then
      echo ""
      echo ">>> [UPLOAD] Uploading ${MODEL_SLUG} | ${method} bundle & HF checkpoints to ${MODELSCOPE_REPO}..."
      local upload_args=(--repo-id "${MODELSCOPE_REPO}" --bundle "${BUNDLE}")
      if [[ -d "${HF_ROOT}" ]]; then
        upload_args+=(--hf-root "${HF_ROOT}")
      fi
      if ! "${PYTHON_BIN}" scripts/export_hf_and_upload.py upload "${upload_args[@]}"; then
        echo "[WARN] ModelScope upload failed for ${MODEL_SLUG}/${method}; local artifacts intact at ${MODEL_OUT_ROOT}." >&2
      fi
    fi
  }

  if command -v flock >/dev/null 2>&1; then
    (
      flock -x 200
      _archive_and_upload
    ) 200>"${LOCK_FILE}"
  else
    _archive_and_upload
  fi
}

# --- Execute Each Model x Arm ---
for model_name in "${MODELS[@]}"; do
  resolve_model_profile "${model_name}"
  MODEL_SLUG="$(sanitize_model_slug "${model_name}")"
  MODEL_OUT_ROOT="${OUT_ROOT_BASE}/${MODEL_SLUG}_${TASK}_s${SEED}"
  HF_ROOT="${MODEL_OUT_ROOT}/hf_checkpoints"
  BUNDLE_PREFIX="${BUNDLE_PREFIX:-cov_opsd_h200}"
  BUNDLE="${MODEL_OUT_ROOT}/${BUNDLE_PREFIX}_${MODEL_SLUG}_${TASK}_tp${M_TP}_s${SEED}_summary_bundle.tar.gz"
  LOCK_FILE="${MODEL_OUT_ROOT}/.archive_upload.lock"

  echo ""
  echo "============================================================"
  echo " MODEL: ${model_name} (tier=${M_TIER}, slug=${MODEL_SLUG})"
  echo "   GPUS/arm=${EFFECTIVE_GPUS} | TP=${M_TP} | MICRO_BS=${M_MICRO_BS} | LOGPROB_MICRO_BS=${M_LOGPROB_MICRO_BS} | GPU_MEM_UTIL=${M_GPU_MEM_UTIL}"
  echo "   PARAM_OFFLOAD=${M_PARAM_OFFLOAD} | OPT_OFFLOAD=${M_OPTIMIZER_OFFLOAD} | LR=${M_LR} | KL=${M_KL}"
  echo "   PARALLEL_2X4=${PARALLEL_2X4} | OUT_ROOT=${MODEL_OUT_ROOT}"
  echo "============================================================"

  OFFLOAD_ARGS=()
  [[ "${M_PARAM_OFFLOAD}" == "1" ]] && OFFLOAD_ARGS+=(--param-offload)
  [[ "${M_OPTIMIZER_OFFLOAD}" == "1" ]] && OFFLOAD_ARGS+=(--optimizer-offload)

  if [[ "${PARALLEL_2X4}" == "1" ]]; then
    # shellcheck disable=SC2206
    ARM_LIST=(${ARMS})
    local_idx=0
    while (( local_idx < ${#ARM_LIST[@]} )); do
      ARM_A="${ARM_LIST[local_idx]}"
      ARM_B="${ARM_LIST[local_idx + 1]:-}"

      if [[ "${DRY_RUN}" == "1" ]]; then
        (
          export CUDA_VISIBLE_DEVICES="0,1,2,3"
          export MASTER_PORT=29511
          run_one_arm "${ARM_A}" "2x4 Slot A GPUs=0,1,2,3 PORT=29511"
        )
        if [[ -n "${ARM_B}" ]]; then
          (
            export CUDA_VISIBLE_DEVICES="4,5,6,7"
            export MASTER_PORT=29611
            run_one_arm "${ARM_B}" "2x4 Slot B GPUs=4,5,6,7 PORT=29611"
          )
        fi
      else
        mkdir -p "${MODEL_OUT_ROOT}"
        RAY_TMP_A="/tmp/ray_cov_A_$$_${local_idx}"
        RAY_TMP_B="/tmp/ray_cov_B_$$_${local_idx}"
        mkdir -p "${RAY_TMP_A}" "${RAY_TMP_B}"
        PID_A=""
        PID_B=""

        echo ">>> [2x4 PAIR] Slot A (GPUs 0-3): ${ARM_A} | Slot B (GPUs 4-7): ${ARM_B:-<none>}"
        (
          export CUDA_VISIBLE_DEVICES="0,1,2,3"
          export RAY_TMPDIR="${RAY_TMP_A}"
          export MASTER_PORT=29511
          run_one_arm "${ARM_A}" "2x4 Slot A GPUs=0,1,2,3"
        ) >"${MODEL_OUT_ROOT}/slot_A_${ARM_A}.log" 2>&1 &
        PID_A=$!

        if [[ -n "${ARM_B}" ]]; then
          sleep 15
          (
            export CUDA_VISIBLE_DEVICES="4,5,6,7"
            export RAY_TMPDIR="${RAY_TMP_B}"
            export MASTER_PORT=29611
            run_one_arm "${ARM_B}" "2x4 Slot B GPUs=4,5,6,7"
          ) >"${MODEL_OUT_ROOT}/slot_B_${ARM_B}.log" 2>&1 &
          PID_B=$!
        fi

        RC_A=0
        RC_B=0
        wait "${PID_A}" || RC_A=$?
        if [[ -n "${PID_B}" ]]; then
          wait "${PID_B}" || RC_B=$?
        fi
        PID_A=""
        PID_B=""
        rm -rf "${RAY_TMP_A}" "${RAY_TMP_B}" 2>/dev/null || true
        RAY_TMP_A=""
        RAY_TMP_B=""

        echo ">>> [2x4 PAIR DONE] Slot A (${ARM_A}): exit=${RC_A} | Slot B (${ARM_B:-none}): exit=${RC_B}"
        if [[ "${RC_A}" -ne 0 || "${RC_B}" -ne 0 ]]; then
          echo "ERROR: 2x4 parallel pair failed (RC_A=${RC_A}, RC_B=${RC_B}). Check logs under ${MODEL_OUT_ROOT}/slot_*.log" >&2
          exit 1
        fi
      fi
      local_idx=$((local_idx + 2))
    done
  else
    for method in ${ARMS}; do
      run_one_arm "${method}" "serial"
    done
  fi
done

echo ""
echo "============================================================"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo " DRY-RUN COMPLETE FOR ALL MODELS & ARMS!"
else
  echo " ALL 2-MODEL COV-OPSD H200 RUNS COMPLETED & VERIFIED!"
  echo " Output root base: ${OUT_ROOT_BASE}"
fi
echo "============================================================"
