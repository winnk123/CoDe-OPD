#!/usr/bin/env bash
# Turnkey 2-Arm WebShop 3B Experiment Launcher (8x H200 NVLink & 8x RTX PRO 6000 PCIe).
#
# Active Arms (strictly single-variable, zero unapproved tweaks):
#   1. grpo_opsd_filler (0 -> 150 steps):
#        Bare Qwen/Qwen2.5-3B-Instruct, identical to skillsd_base EXCEPT
#        +algorithm.cord.teacher_skill_mode="filler" (length-matched neutral prose, |tok_diff| <= 2).
#   2. arm2_s60_to_grpo (90 steps = Steps 61 -> 150):
#        Starts from merged HF checkpoint webshop_cov_opsd_3b_skillsd_base_step60
#        (auto-downloaded from ModelScope zcy12333/CoDe-OPD-StageA-SearchQA-A800 if
#        ARM2_S60_MODEL_PATH is unset), fresh AdamW optimizer (trainer.resume_mode=disable),
#        pure GRPO (cord.recipe="none", OPSD disabled).
#
# Default ModelScope upload target:
#   MODELSCOPE_REPO="zcy12333/CoDe-OPD-StageA-WebShop"
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

print_help() {
  cat << 'EOF'
Usage:
  [ENV_VARS] bash scripts/run_webshop_filler_and_plasticity.sh [--help]

Defaults (zero-env bare execution):
  TASK=webshop
  ARMS="grpo_opsd_filler arm2_s60_to_grpo"
  GPUS=8
  PROFILE=auto                    (auto | h200 | pro6000)
  TP=1                            (zero TP sharding overhead on 8x 96GB/141GB for 3B)
  MICRO_BS=4                      (PROFILE=h200 defaults to 8; 8*4=32 divides mini_bs=64)
  LOGPROB_MICRO_BS=8              (PROFILE=h200 defaults to 16)
  GPU_MEM_UTIL=0.55               (PROFILE=h200 defaults to 0.65)
  PARAM_OFFLOAD=0                 (false)
  OPTIMIZER_OFFLOAD=0             (false)
  ARM1_MODEL=Qwen/Qwen2.5-3B-Instruct
  ARM1_STEPS=150                  (SAVE_FREQ=30 -> exports steps 30 60 90 120 150)
  ARM2_STEPS=90                   (SAVE_FREQ=30 -> exports steps 30 60 90 = total 90 120 150)
  ARM2_S60_MODEL_PATH=""          (auto-downloads webshop_cov_opsd_3b_skillsd_base_step60 from
                                   zcy12333/CoDe-OPD-StageA-SearchQA-A800 into MODELSCOPE_CACHE)
  TEST_FREQ=10                    (val 128 fixed goals T=0.0; final eval 500x4 T=0.4)
  SEED=0
  MODELSCOPE_REPO=zcy12333/CoDe-OPD-StageA-WebShop
  OUT_ROOT_BASE=./outputs/webshop_filler_plasticity

Examples:
  # 1. Zero-env bare dry-run (no GPUs or network touched):
  DRY_RUN=1 bash scripts/run_webshop_filler_and_plasticity.sh

  # 2. Run both arms on 8x H200 (higher throughput H200 profile) or 8x RTX PRO 6000 (auto/pro6000):
  export HF_HOME=/data/hf_cache
  export MODELSCOPE_CACHE=/data/modelscope_cache
  export MODELSCOPE_API_TOKEN="<token>"
  bash scripts/run_webshop_filler_and_plasticity.sh                # auto-detects H200 vs PRO 6000
  PROFILE=h200 bash scripts/run_webshop_filler_and_plasticity.sh   # optional H200 MICRO_BS=8 profile
  PROFILE=pro6000 bash scripts/run_webshop_filler_and_plasticity.sh
EOF
}

for arg in "$@"; do
  case "${arg}" in
    -h|--help)
      print_help
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument '${arg}'. Use --help for usage." >&2
      exit 1
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

# --- Core Experiment Defaults (Strictly Aligned) ---
export TASK="${TASK:-webshop}"
export ARMS="${ARMS:-grpo_opsd_filler arm2_s60_to_grpo}"
export GPUS="${GPUS:-8}"
export PROFILE="${PROFILE:-auto}"
export SEED="${SEED:-0}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export TEST_FREQ="${TEST_FREQ:-10}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-128}"
export ROLLOUT_N="${ROLLOUT_N:-8}"
export MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-64}"
export MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-4096}"
export MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-512}"
export ENV_MAX_STEPS="${ENV_MAX_STEPS:-15}"
export LR="${LR:-1e-6}"
export KL_LOSS_COEF="${KL_LOSS_COEF:-0.01}"
export SKILL_PATH="${SKILL_PATH:-${REPO_ROOT}/skills/webshop}"
export LOGGER="${LOGGER:-console}"
export PROJECT_NAME="${PROJECT_NAME:-webshop-filler-plasticity}"
export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/webshop_filler_plasticity}"

# --- Arm-Specific Models, Steps & Export Checkpoints ---
export ARM1_MODEL="${ARM1_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export ARM1_STEPS="${ARM1_STEPS:-150}"
export EXPORT_STEPS_ARM1="${EXPORT_STEPS_ARM1:-30 60 90 120 150}"

export ARM2_S60_MODELSCOPE_REPO="${ARM2_S60_MODELSCOPE_REPO:-zcy12333/CoDe-OPD-StageA-SearchQA-A800}"
export ARM2_S60_MODELSCOPE_SUBPATH="${ARM2_S60_MODELSCOPE_SUBPATH:-webshop_cov_opsd_3b_s0_09e3e55/hf_exports/webshop_cov_opsd_3b_skillsd_base_step60}"
export ARM2_S60_MODEL_PATH="${ARM2_S60_MODEL_PATH:-}"
export ARM2_STEPS="${ARM2_STEPS:-90}"
export EXPORT_STEPS_ARM2="${EXPORT_STEPS_ARM2:-30 60 90}"

# --- Upload Target & Execution Flags ---
export MODELSCOPE_REPO="${MODELSCOPE_REPO:-zcy12333/CoDe-OPD-StageA-WebShop}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
RESUME_SKIP_DONE="${RESUME_SKIP_DONE:-1}"
AUTO_SETUP_WEBSHOP="${AUTO_SETUP_WEBSHOP:-1}"
EXPORT_HF="${EXPORT_HF:-1}"

if [[ "${TASK}" != "webshop" ]]; then
  echo "ERROR: This two-arm experiment launcher is locked to TASK=webshop (got TASK='${TASK}')." >&2
  exit 1
fi

# --- Shared Cache Preservation (Rule 4: never overwrite caller HF_HOME / MODELSCOPE_CACHE) ---
if [[ -z "${HF_HOME:-}" ]]; then
  export HF_HOME="${OUT_ROOT_BASE}/.cache/huggingface"
fi
if [[ -z "${MODELSCOPE_CACHE:-}" ]]; then
  export MODELSCOPE_CACHE="${OUT_ROOT_BASE}/.cache/modelscope"
fi

# --- Hardware Profile Resolution (8x H200 NVLink vs 8x RTX PRO 6000 PCIe) ---
case "${PROFILE}" in
  h200)
    TP="${TP:-1}"
    MICRO_BS="${MICRO_BS:-8}"
    LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-16}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
    PARAM_OFFLOAD="${PARAM_OFFLOAD:-0}"
    OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-0}"
    if [[ "${KEEP_NCCL_ENV:-0}" != "1" ]]; then
      unset NCCL_IB_DISABLE NCCL_P2P_DISABLE
    fi
    ;;
  pro6000)
    TP="${TP:-1}"
    MICRO_BS="${MICRO_BS:-4}"
    LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-8}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
    PARAM_OFFLOAD="${PARAM_OFFLOAD:-0}"
    OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-0}"
    export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
    ;;
  auto)
    TP="${TP:-1}"
    MICRO_BS="${MICRO_BS:-4}"
    LOGPROB_MICRO_BS="${LOGPROB_MICRO_BS:-8}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.55}"
    PARAM_OFFLOAD="${PARAM_OFFLOAD:-0}"
    OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-0}"
    ;;
  *)
    echo "ERROR: Unsupported PROFILE='${PROFILE}'. Expected auto, h200, or pro6000." >&2
    exit 1
    ;;
esac

export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib/jvm" ]]; then
  export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"
fi

# Validate batch/GPU divisibility up front (works even in DRY_RUN=1)
if (( GPUS % TP != 0 )); then
  echo "ERROR: GPUS=${GPUS} is not divisible by TP=${TP}." >&2
  exit 1
fi
if (( MINI_BATCH_SIZE % (GPUS * MICRO_BS) != 0 )); then
  echo "ERROR: MINI_BATCH_SIZE=${MINI_BATCH_SIZE} is not divisible by GPUS*MICRO_BS=$((GPUS * MICRO_BS))." >&2
  exit 1
fi

OFFLOAD_ARGS=()
[[ "${PARAM_OFFLOAD}" == "1" ]] && OFFLOAD_ARGS+=(--param-offload)
[[ "${OPTIMIZER_OFFLOAD}" == "1" ]] && OFFLOAD_ARGS+=(--optimizer-offload)

OUT_ROOT="${OUT_ROOT_BASE}/qwen2.5-3b-instruct_webshop_s${SEED}"
HF_ROOT="${OUT_ROOT}/hf_checkpoints"

# Resolve Arm 2 starting checkpoint path (placeholder in DRY_RUN, verified/downloaded in live run)
resolve_arm2_model_path() {
  if [[ -n "${ARM2_S60_MODEL_PATH}" ]]; then
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "${ARM2_S60_MODEL_PATH}"
      return 0
    fi
    "${PYTHON_BIN}" scripts/export_hf_and_upload.py verify-ckpt --ckpt-dir "${ARM2_S60_MODEL_PATH}"
    return 0
  fi

  local default_cached="${MODELSCOPE_CACHE}/${ARM2_S60_MODELSCOPE_REPO}/${ARM2_S60_MODELSCOPE_SUBPATH}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "${default_cached}"
    return 0
  fi

  echo "[Arm 2] Resolving starting checkpoint ${ARM2_S60_MODELSCOPE_REPO}/${ARM2_S60_MODELSCOPE_SUBPATH} into ${MODELSCOPE_CACHE} ..." >&2
  "${PYTHON_BIN}" scripts/export_hf_and_upload.py download-ckpt \
    --repo-id "${ARM2_S60_MODELSCOPE_REPO}" \
    --subpath "${ARM2_S60_MODELSCOPE_SUBPATH}" \
    --cache-dir "${MODELSCOPE_CACHE}"
}

echo "============================================================"
echo " WebShop 3B Two-Arm Experiment (8x H200 / 8x RTX PRO 6000)"
echo "============================================================"
echo "TASK             : ${TASK} (prompt=${MAX_PROMPT_LEN}, resp=${MAX_RESPONSE_LEN}, max_steps=${ENV_MAX_STEPS}, mini_bs=${MINI_BATCH_SIZE})"
echo "ARMS             : ${ARMS}"
echo "PROFILE / GPUS   : ${PROFILE} | GPUS=${GPUS} | TP=${TP} | MICRO_BS=${MICRO_BS} | LOGPROB_BS=${LOGPROB_MICRO_BS} | MEM=${GPU_MEM_UTIL}"
echo "OFFLOAD          : param_offload=${PARAM_OFFLOAD}, optimizer_offload=${OPTIMIZER_OFFLOAD}"
echo "ARM 1            : grpo_opsd_filler | model=${ARM1_MODEL} | steps=${ARM1_STEPS} | save_freq=${SAVE_FREQ} | export=[${EXPORT_STEPS_ARM1}]"
echo "ARM 2            : arm2_s60_to_grpo | model=${ARM2_S60_MODEL_PATH:-<auto-download ${ARM2_S60_MODELSCOPE_REPO}/${ARM2_S60_MODELSCOPE_SUBPATH}>} | steps=${ARM2_STEPS} | save_freq=${SAVE_FREQ} | export=[${EXPORT_STEPS_ARM2}]"
echo "SEED / TEST_FREQ : ${SEED} / ${TEST_FREQ} (val=${VAL_BATCH_SIZE}, final eval=500x4 T=0.4)"
echo "HF_HOME          : ${HF_HOME}"
echo "MODELSCOPE_CACHE : ${MODELSCOPE_CACHE}"
echo "MODELSCOPE_REPO  : ${MODELSCOPE_REPO} (token_set=$( [[ -n "${MODELSCOPE_API_TOKEN:-}" ]] && echo yes || echo no ))"
echo "OUT_ROOT         : ${OUT_ROOT}"
echo "DRY_RUN          : ${DRY_RUN}"
echo "============================================================"

if [[ "${DRY_RUN}" != "1" && "${SKIP_PREFLIGHT}" != "1" ]]; then
  echo ""
  echo "[Preflight 1/4] Checking GPUs, Blackwell/NVLink env, disk space, and Python/Java packages..."
  nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader
  GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  if [[ "${GPU_COUNT}" -lt "${GPUS}" ]]; then
    echo "ERROR: Requested ${GPUS} GPUs, but only ${GPU_COUNT} visible." >&2
    exit 1
  fi

  GPU0_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  if [[ "${PROFILE}" == "auto" ]]; then
    if echo "${GPU0_NAME}" | grep -qiE "PRO 6000|RTX"; then
      export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
      export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
      echo "[Auto-Profile] Detected PCIe/RTX GPU (${GPU0_NAME}): NCCL_IB_DISABLE=${NCCL_IB_DISABLE}, NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE}"
    else
      if [[ "${KEEP_NCCL_ENV:-0}" != "1" ]]; then
        unset NCCL_IB_DISABLE NCCL_P2P_DISABLE
      fi
      echo "[Auto-Profile] Detected datacenter GPU (${GPU0_NAME}): NVLink/default NCCL preserved"
    fi
  fi

  mkdir -p "${OUT_ROOT}" "${HF_HOME}" "${MODELSCOPE_CACHE}"
  FREE_GIB="$(df -BG --output=avail "${OUT_ROOT}" | tail -n 1 | tr -dc '0-9')"
  REQ_GIB=230
  echo "Free disk on ${OUT_ROOT}: ${FREE_GIB} GiB (recommended >= ${REQ_GIB} GiB for both arms + 8 merged HF ckpts + 64 GiB reserve)"
  if [[ "${FREE_GIB}" -lt 160 ]]; then
    echo "ERROR: Free disk (${FREE_GIB} GiB) is below minimum safe threshold (160 GiB). Point OUT_ROOT_BASE to a larger disk." >&2
    exit 1
  fi

  "${PYTHON_BIN}" - << 'PYEOF'
import importlib, os, shutil, sys, torch
if not torch.cuda.is_available():
    print("ERROR: CUDA not available for PyTorch.", file=sys.stderr)
    sys.exit(1)
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
arches = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
print(f"[GPU Check] GPU0={name}, compute_cap=sm_{cap[0]}{cap[1]}, torch={torch.__version__}, cuda={torch.version.cuda}")
if cap[0] >= 12 and arches and not any(("120" in a or "12." in a) for a in arches):
    print(f"ERROR: Blackwell GPU (sm_{cap[0]}{cap[1]}) detected but PyTorch arch list {arches} lacks sm_120.", file=sys.stderr)
    sys.exit(1)

req = ["torch", "vllm", "transformers", "flash_attn", "ray", "pytest", "pyserini", "spacy"]
if os.environ.get("MODELSCOPE_API_TOKEN", "").strip() or not os.environ.get("ARM2_S60_MODEL_PATH", "").strip():
    req.append("modelscope")
missing = []
for mod in req:
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{mod} ({exc})")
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
  echo "[Preflight 2/4] Checking WebShop assets..."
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

  echo ""
  echo "[Preflight 3/4] Running unit tests (tests/test_filler_and_plasticity.py)..."
  if [[ -f "tests/test_filler_and_plasticity.py" ]]; then
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m pytest -q tests/test_filler_and_plasticity.py
  fi

  echo ""
  echo "[Preflight 4/4] Preflight passed."
elif [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${OUT_ROOT}" "${HF_HOME}" "${MODELSCOPE_CACHE}"
  export WEBSHOP_DATA="${WEBSHOP_DATA:-${REPO_ROOT}/data/webshop}"
  export WEBSHOP_INDEX="${WEBSHOP_INDEX:-${WEBSHOP_DATA}/indexes}"
fi

run_arm() {
  local arm="$1"
  local arm_model=""
  local arm_steps=""
  local arm_export_steps=""
  local arm_req_ckpts_csv=""

  case "${arm}" in
    grpo_opsd_filler)
      arm_model="${ARM1_MODEL}"
      arm_steps="${ARM1_STEPS}"
      arm_export_steps="${EXPORT_STEPS_ARM1}"
      arm_req_ckpts_csv="$(echo "${arm_export_steps}" | tr ' ' ',')"
      ;;
    arm2_s60_to_grpo)
      arm_model="$(resolve_arm2_model_path)"
      arm_steps="${ARM2_STEPS}"
      arm_export_steps="${EXPORT_STEPS_ARM2}"
      arm_req_ckpts_csv="$(echo "${arm_export_steps}" | tr ' ' ',')"
      ;;
    *)
      echo "ERROR: Unsupported arm '${arm}'. Supported arms: grpo_opsd_filler, arm2_s60_to_grpo." >&2
      exit 1
      ;;
  esac

  local arm_dir="${OUT_ROOT}/${arm}"
  local exp_name="webshop-3b-${arm}-s${SEED}"
  local bundle="${OUT_ROOT}/webshop_3b_${arm}_s${SEED}_summary_bundle.tar.gz"

  local common_args=(
    --task "${TASK}"
    --method "${arm}"
    --model "${arm_model}"
    --gpus "${GPUS}"
    --tensor-parallel "${TP}"
    --micro-batch-size "${MICRO_BS}"
    --logprob-micro-batch-size "${LOGPROB_MICRO_BS}"
    --mini-batch-size "${MINI_BATCH_SIZE}"
    --max-prompt-length "${MAX_PROMPT_LEN}"
    --max-response-length "${MAX_RESPONSE_LEN}"
    --max-steps "${ENV_MAX_STEPS}"
    --skills-dir "${SKILL_PATH}"
    --lr "${LR}"
    --kl-loss-coef "${KL_LOSS_COEF}"
    --gpu-memory-utilization "${GPU_MEM_UTIL}"
    --seed "${SEED}"
    --project-name "${PROJECT_NAME}"
    --experiment-name "${exp_name}"
    --output-dir "${arm_dir}"
    ${OFFLOAD_ARGS[@]+"${OFFLOAD_ARGS[@]}"}
  )

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo ""
    echo ">>> [DRY-RUN][TRAIN] ${arm} | model=${arm_model} | steps=${arm_steps} | save_freq=${SAVE_FREQ} | export=[${arm_export_steps}]"
    "${PYTHON_BIN}" -m cord.launch train \
      "${common_args[@]}" \
      --steps "${arm_steps}" \
      --save-freq "${SAVE_FREQ}" \
      --test-freq "${TEST_FREQ}" \
      --train-batch-size "${TRAIN_BATCH_SIZE}" \
      --val-batch-size "${VAL_BATCH_SIZE}" \
      --rollout-n "${ROLLOUT_N}" \
      --logger "${LOGGER}" \
      --dry-run

    echo ""
    echo ">>> [DRY-RUN][EVAL] ${arm} | 500x4 T=0.4 | checkpoint=${arm_dir}/checkpoints/global_step_${arm_steps}"
    "${PYTHON_BIN}" -m cord.launch evaluate \
      "${common_args[@]}" \
      --steps "${arm_steps}" \
      --checkpoint "${arm_dir}/checkpoints/global_step_${arm_steps}" \
      --dry-run
    return 0
  fi

  local verify_eval_args=()
  [[ "${SKIP_EVAL}" != "1" ]] && verify_eval_args+=(--require-eval)

  mkdir -p "${OUT_ROOT}"
  if [[ "${RESUME_SKIP_DONE}" == "1" ]] && "${PYTHON_BIN}" scripts/verify_deliverables.py "${arm_dir}" \
      --method "${arm}" --gpus "${GPUS}" --steps "${arm_steps}" --required-ckpt-steps "${arm_req_ckpts_csv}" \
      ${verify_eval_args[@]+"${verify_eval_args[@]}"} >/dev/null 2>&1; then
    echo ""
    echo ">>> [RESUME] ${arm} already completed & verified at ${arm_dir}; skipping train/eval."
  else
    echo ""
    echo "============================================================"
    echo " >>> [TRAIN] ${arm} | model=${arm_model} | steps=${arm_steps} (GPUS=${GPUS}, TP=${TP}) -> ${arm_dir}"
    echo "============================================================"
    "${PYTHON_BIN}" -m cord.launch train \
      "${common_args[@]}" \
      --steps "${arm_steps}" \
      --save-freq "${SAVE_FREQ}" \
      --test-freq "${TEST_FREQ}" \
      --train-batch-size "${TRAIN_BATCH_SIZE}" \
      --val-batch-size "${VAL_BATCH_SIZE}" \
      --rollout-n "${ROLLOUT_N}" \
      --logger "${LOGGER}"

    if [[ "${SKIP_EVAL}" != "1" ]]; then
      echo ""
      echo "============================================================"
      echo " >>> [EVAL] ${arm} | global_step_${arm_steps} | 500 goals x 4 passes (T=0.4)"
      echo "============================================================"
      "${PYTHON_BIN}" -m cord.launch evaluate \
        "${common_args[@]}" \
        --steps "${arm_steps}" \
        --checkpoint "${arm_dir}/checkpoints/global_step_${arm_steps}"
    fi

    echo ""
    echo ">>> [VERIFY] Checking deliverables for ${arm}..."
    "${PYTHON_BIN}" scripts/verify_deliverables.py "${arm_dir}" \
      --method "${arm}" \
      --gpus "${GPUS}" \
      --steps "${arm_steps}" \
      --required-ckpt-steps "${arm_req_ckpts_csv}" \
      ${verify_eval_args[@]+"${verify_eval_args[@]}"}
  fi

  if [[ "${EXPORT_HF}" == "1" ]]; then
    mkdir -p "${HF_ROOT}"
    for step in ${arm_export_steps}; do
      local actor_dir="${arm_dir}/checkpoints/global_step_${step}/actor"
      local out_hf_dir="${HF_ROOT}/webshop_3b_${arm}_s${SEED}_step_${step}"
      if [[ -d "${actor_dir}" && ! -f "${out_hf_dir}/config.json" ]]; then
        "${PYTHON_BIN}" scripts/export_hf_and_upload.py merge \
          --actor-dir "${actor_dir}" \
          --out-dir "${out_hf_dir}"
      fi
    done
  fi

  echo ""
  echo ">>> [ARCHIVE] Packaging per-arm deliverable bundle: ${bundle}"
  (
    cd "${OUT_ROOT}"
    find "${arm}" -maxdepth 7 \( \
      -name "metrics.jsonl" -o \
      -name "summary.json" -o \
      -name "per_pass.json" -o \
      -name "config.json" -o \
      -name "command.txt" -o \
      -name "provenance.json" -o \
      -name "run.log" -o \
      -path "*/evaluation/traces/*.jsonl" \
    \) -print0 | tar --null -czf "${bundle}.tmp" --files-from=-
    mv -f "${bundle}.tmp" "${bundle}"
  )
  ls -lh "${bundle}"

  if [[ -n "${MODELSCOPE_API_TOKEN:-}" && -n "${MODELSCOPE_REPO}" ]]; then
    echo ""
    echo ">>> [UPLOAD] Uploading ${arm} bundle + merged HF checkpoints -> ${MODELSCOPE_REPO}..."
    local upload_args=(--repo-id "${MODELSCOPE_REPO}" --bundle "${bundle}")
    if [[ -d "${HF_ROOT}" ]]; then
      upload_args+=(--hf-root "${HF_ROOT}")
    fi
    if ! "${PYTHON_BIN}" scripts/export_hf_and_upload.py upload "${upload_args[@]}"; then
      echo "[WARN] ModelScope upload failed for ${arm}; local artifacts remain intact at ${OUT_ROOT}." >&2
    fi
  fi
}

for arm in ${ARMS}; do
  run_arm "${arm}"
done

echo ""
echo "============================================================"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo " DRY-RUN COMPLETE FOR ALL ARMS (${ARMS})!"
else
  echo " ALL ARMS COMPLETED & VERIFIED (${ARMS})!"
  echo " Output root: ${OUT_ROOT}"
  echo " ModelScope target: ${MODELSCOPE_REPO}"
fi
echo "============================================================"
