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
  MODELSCOPE_SUBDIR=webshop_filler_plasticity_3b_s0  (isolated remote subtree: {live,bundles,hf_exports}/)
  MODELSCOPE_API_TOKEN / MODELSCOPE_TOKEN  (either env var accepted for upload/download)
  LIVE_UPLOAD=1                   (1=periodic live sync during training; 0=disable)
  LIVE_UPLOAD_INTERVAL=600        (live sync interval in seconds; default 600s = 10 min)
  LIVE_UPLOAD_CKPTS=1             (1=serial CPU merge & single-step HF upload of completed steps; 0=records only)
  OUT_ROOT_BASE=./outputs/webshop_filler_plasticity

Examples:
  # 1. Zero-env bare dry-run (no GPUs or network touched):
  DRY_RUN=1 bash scripts/run_webshop_filler_and_plasticity.sh

  # 2. Run both arms on 8x H200 (higher throughput H200 profile) or 8x RTX PRO 6000 (auto/pro6000):
  export HF_HOME=/data/hf_cache
  export MODELSCOPE_CACHE=/data/modelscope_cache
  export MODELSCOPE_API_TOKEN="<token>"   # or export MODELSCOPE_TOKEN="<token>"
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
EXPORT_UPLOAD_SCRIPT="${EXPORT_UPLOAD_SCRIPT:-${REPO_ROOT}/scripts/export_hf_and_upload.py}"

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
export MODELSCOPE_API_TOKEN="${MODELSCOPE_API_TOKEN:-${MODELSCOPE_TOKEN:-}}"
export MODELSCOPE_REPO="${MODELSCOPE_REPO:-zcy12333/CoDe-OPD-StageA-WebShop}"
export MODELSCOPE_SUBDIR="${MODELSCOPE_SUBDIR:-webshop_filler_plasticity_3b_s${SEED}}"
export LIVE_UPLOAD="${LIVE_UPLOAD:-1}"
export LIVE_UPLOAD_INTERVAL="${LIVE_UPLOAD_INTERVAL:-600}"
export LIVE_UPLOAD_CKPTS="${LIVE_UPLOAD_CKPTS:-1}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_PREFLIGHT="${SKIP_PREFLIGHT:-0}"
RESUME_SKIP_DONE="${RESUME_SKIP_DONE:-1}"
AUTO_SETUP_WEBSHOP="${AUTO_SETUP_WEBSHOP:-1}"
EXPORT_HF="${EXPORT_HF:-1}"

if ! [[ "${LIVE_UPLOAD_INTERVAL}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: LIVE_UPLOAD_INTERVAL must be a positive integer (seconds), got '${LIVE_UPLOAD_INTERVAL}'." >&2
  exit 1
fi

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
    "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" verify-ckpt --ckpt-dir "${ARM2_S60_MODEL_PATH}"
    return 0
  fi

  local default_cached="${MODELSCOPE_CACHE}/${ARM2_S60_MODELSCOPE_REPO}/${ARM2_S60_MODELSCOPE_SUBPATH}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "${default_cached}"
    return 0
  fi

  echo "[Arm 2] Resolving starting checkpoint ${ARM2_S60_MODELSCOPE_REPO}/${ARM2_S60_MODELSCOPE_SUBPATH} into ${MODELSCOPE_CACHE} ..." >&2
  "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" download-ckpt \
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
echo "MODELSCOPE_REPO  : ${MODELSCOPE_REPO}${MODELSCOPE_SUBDIR:+/${MODELSCOPE_SUBDIR}} (token_set=$( [[ -n "${MODELSCOPE_API_TOKEN:-}" ]] && echo yes || echo no ))"
echo "LIVE_UPLOAD      : LIVE_UPLOAD=${LIVE_UPLOAD} (interval=${LIVE_UPLOAD_INTERVAL}s, ckpts=${LIVE_UPLOAD_CKPTS})"
echo "OUT_ROOT         : ${OUT_ROOT}"
echo "DRY_RUN          : ${DRY_RUN}"
echo "============================================================"

if [[ "${DRY_RUN}" != "1" && "${SKIP_PREFLIGHT}" != "1" && "${LIVE_UPLOAD_TEST_ONLY:-0}" != "1" ]]; then
  echo ""
  echo "[Preflight 1/5] Checking GPUs, Blackwell/NVLink env, disk space, and Python/Java packages..."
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
  echo "Free disk on ${OUT_ROOT}: ${FREE_GIB} GiB (required >= ${REQ_GIB} GiB for both arms + 8 merged HF ckpts + 64 GiB reserve)"
  if [[ "${FREE_GIB}" -lt "${REQ_GIB}" ]]; then
    echo "ERROR: Free disk (${FREE_GIB} GiB) is below required safe threshold (${REQ_GIB} GiB). Point OUT_ROOT_BASE to a larger disk." >&2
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
  echo "[Preflight 2/5] Checking WebShop assets..."
  export WEBSHOP_DATA="${WEBSHOP_DATA:-${REPO_ROOT}/data/webshop}"
  export WEBSHOP_INDEX="${WEBSHOP_INDEX:-${WEBSHOP_DATA}/indexes}"
  if [[ ! -f "${WEBSHOP_DATA}/items_shuffle_1000.json" || ! -f "${WEBSHOP_DATA}/index_manifest.json" || ! -d "${WEBSHOP_INDEX}" ]]; then
    if [[ "${AUTO_SETUP_WEBSHOP}" == "1" ]]; then
      echo "WebShop assets not found at ${WEBSHOP_DATA}; running scripts/setup_webshop.sh..."
      PYTHON_BIN="${PYTHON_BIN}" bash scripts/setup_webshop.sh --directory "${WEBSHOP_DATA}"
    else
      echo "ERROR: Missing WEBSHOP_DATA=${WEBSHOP_DATA} or WEBSHOP_INDEX=${WEBSHOP_INDEX}." >&2
      exit 1
    fi
  fi
  echo "Verified WEBSHOP_DATA=${WEBSHOP_DATA} | WEBSHOP_INDEX=${WEBSHOP_INDEX}"

  echo ""
  echo "[Preflight 3/5] Checking Arm 2 starting checkpoint (eager download/verify)..."
  if [[ " ${ARMS} " == *" arm2_s60_to_grpo "* ]]; then
    ARM2_S60_MODEL_PATH="$(resolve_arm2_model_path)"
    export ARM2_S60_MODEL_PATH
    echo "Verified ARM2_S60_MODEL_PATH=${ARM2_S60_MODEL_PATH}"
  else
    echo "arm2_s60_to_grpo not in ARMS; skipping Arm 2 checkpoint preflight."
  fi

  echo ""
  echo "[Preflight 4/5] Running unit tests (tests/test_filler_and_plasticity.py)..."
  if [[ -f "tests/test_filler_and_plasticity.py" ]]; then
    PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m pytest -q tests/test_filler_and_plasticity.py
  fi

  echo ""
  echo "[Preflight 5/5] Preflight passed."
elif [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${OUT_ROOT}" "${HF_HOME}" "${MODELSCOPE_CACHE}"
  export WEBSHOP_DATA="${WEBSHOP_DATA:-${REPO_ROOT}/data/webshop}"
  export WEBSHOP_INDEX="${WEBSHOP_INDEX:-${WEBSHOP_DATA}/indexes}"
fi

LIVE_UPLOAD_PID=""

stop_live_upload_watcher() {
  if [[ -n "${LIVE_UPLOAD_PID}" ]]; then
    if kill -0 "${LIVE_UPLOAD_PID}" 2>/dev/null; then
      if command -v pkill >/dev/null 2>&1; then
        pkill -TERM -P "${LIVE_UPLOAD_PID}" 2>/dev/null || true
      fi
      kill "${LIVE_UPLOAD_PID}" 2>/dev/null || true
      wait "${LIVE_UPLOAD_PID}" 2>/dev/null || true
    fi
    LIVE_UPLOAD_PID=""
  fi
  # Clean any interrupted live merge .tmp directories before post-arm final merge/upload runs.
  if [[ -n "${HF_ROOT:-}" && -d "${HF_ROOT}" ]]; then
    rm -rf "${HF_ROOT}"/*.tmp 2>/dev/null || true
  fi
}

cleanup_on_exit() {
  stop_live_upload_watcher
}
trap cleanup_on_exit EXIT INT TERM

_live_upload_once() {
  local arm="$1"
  local arm_dir="$2"
  local live_bundle="$3"
  local state_file="$4"

  [[ -d "${arm_dir}" ]] || return 0

  local list_file="${live_bundle}.files"
  local fp=""
  fp="$("${PYTHON_BIN}" - "${OUT_ROOT}" "${arm}" "${list_file}" << 'PYEOF'
import os, sys
from pathlib import Path

out_root = Path(sys.argv[1])
arm = sys.argv[2]
list_file = Path(sys.argv[3])
arm_dir = out_root / arm
if not arm_dir.is_dir():
    sys.exit(0)

exact_names = {
    "metrics.jsonl",
    "summary.json",
    "per_pass.json",
    "config.json",
    "command.txt",
    "provenance.json",
    "run.log",
}
matches = []
for dirpath, _, filenames in os.walk(arm_dir):
    rel_dir = Path(dirpath).relative_to(out_root)
    if len(rel_dir.parts) > 7:
        continue
    is_traces = len(rel_dir.parts) >= 2 and rel_dir.parts[-2:] == ("evaluation", "traces")
    for fn in filenames:
        if fn in exact_names or (is_traces and fn.endswith(".jsonl")):
            p = Path(dirpath) / fn
            try:
                st = p.stat()
            except OSError:
                continue
            rel = str(p.relative_to(out_root))
            matches.append((rel, st.st_size, st.st_mtime_ns))

matches.sort(key=lambda x: x[0])
if not matches:
    sys.exit(0)

list_file.write_bytes(b"\x00".join(rel.encode("utf-8") for rel, _, _ in matches) + b"\x00")
print("|".join(f"{rel}:{sz}:{mt}" for rel, sz, mt in matches))
PYEOF
)" || return 0

  if [[ -z "${fp}" ]]; then
    return 0
  fi

  local prev_fp=""
  [[ -f "${state_file}" ]] && prev_fp="$(cat "${state_file}" 2>/dev/null || true)"
  if [[ "${fp}" == "${prev_fp}" ]]; then
    return 0
  fi

  local tar_rc=0
  if tar --version 2>/dev/null | grep -qi "gnu"; then
    (cd "${OUT_ROOT}" && tar --ignore-failed-read --warning=no-file-changed --null -czf "${live_bundle}.tmp" --files-from="${list_file}") || tar_rc=$?
    if [[ "${tar_rc}" -ne 0 && "${tar_rc}" -ne 1 ]]; then
      echo "[live_upload][WARN] $(date -u +%FT%TZ) tar failed (rc=${tar_rc}) for ${arm}; will retry next interval."
      rm -f "${live_bundle}.tmp" "${list_file}"
      return 0
    fi
  else
    (cd "${OUT_ROOT}" && tar --null -czf "${live_bundle}.tmp" -T "${list_file}") || tar_rc=$?
    if [[ "${tar_rc}" -ne 0 ]]; then
      echo "[live_upload][WARN] $(date -u +%FT%TZ) tar failed (rc=${tar_rc}) for ${arm}; will retry next interval."
      rm -f "${live_bundle}.tmp" "${list_file}"
      return 0
    fi
  fi
  rm -f "${list_file}"

  if [[ ! -s "${live_bundle}.tmp" ]]; then
    rm -f "${live_bundle}.tmp"
    return 0
  fi
  mv -f "${live_bundle}.tmp" "${live_bundle}"

  echo "[live_upload] $(date -u +%FT%TZ) Uploading live records for ${arm} -> ${MODELSCOPE_REPO}/${MODELSCOPE_SUBDIR}/live/$(basename "${live_bundle}")"
  if "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" upload \
      --repo-id "${MODELSCOPE_REPO}" \
      --repo-subdir "${MODELSCOPE_SUBDIR}" \
      --bundle-subdir "live" \
      --bundle "${live_bundle}" \
      --commit-message "Live sync ${arm} records"; then
    printf '%s' "${fp}" > "${state_file}"
    echo "[live_upload] $(date -u +%FT%TZ) Sync succeeded for ${arm}."
  else
    echo "[live_upload][WARN] $(date -u +%FT%TZ) Upload failed for ${arm}; training continues unaffected."
  fi
}

_live_upload_ckpts_once() {
  local arm="$1"
  local arm_dir="$2"
  local arm_export_steps="${3:-}"

  if [[ "${LIVE_UPLOAD_CKPTS}" != "1" || "${EXPORT_HF}" != "1" || -z "${arm_export_steps}" ]]; then
    return 0
  fi

  local latest_file="${arm_dir}/checkpoints/latest_checkpointed_iteration.txt"
  [[ -f "${latest_file}" ]] || return 0

  local latest_iter=""
  latest_iter="$(tr -dc '0-9' < "${latest_file}" 2>/dev/null || true)"
  [[ -n "${latest_iter}" ]] || return 0

  mkdir -p "${HF_ROOT}"
  local step=""
  for step in ${arm_export_steps}; do
    if (( step > latest_iter )); then
      continue
    fi

    local ckpt_name="webshop_3b_${arm}_s${SEED}_step_${step}"
    local done_marker="${HF_ROOT}/.uploaded_${ckpt_name}"
    if [[ -f "${done_marker}" ]]; then
      continue
    fi

    local actor_dir="${arm_dir}/checkpoints/global_step_${step}/actor"
    [[ -d "${actor_dir}" ]] || continue

    # Verify all GPUS FSDP rank shards (0..GPUS-1) exist and are non-empty before merging.
    local missing_shard=0
    local r=0
    while (( r < GPUS )); do
      if [[ ! -s "${actor_dir}/model_world_size_${GPUS}_rank_${r}.pt" ]]; then
        missing_shard=1
        break
      fi
      r=$((r + 1))
    done
    if [[ "${missing_shard}" == "1" ]]; then
      continue
    fi

    local out_hf_dir="${HF_ROOT}/${ckpt_name}"
    local tmp_hf_dir="${out_hf_dir}.tmp"

    if [[ ! -f "${out_hf_dir}/config.json" ]]; then
      rm -rf "${tmp_hf_dir}"
      echo "[live_upload] $(date -u +%FT%TZ) CPU-merging ${arm} step ${step} -> ${out_hf_dir}"
      local merge_rc=0
      CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" merge \
        --actor-dir "${actor_dir}" \
        --out-dir "${tmp_hf_dir}" &
      _child_pid=$!
      wait "${_child_pid}" || merge_rc=$?
      _child_pid=""
      if [[ "${merge_rc}" -ne 0 ]]; then
        echo "[live_upload][WARN] $(date -u +%FT%TZ) CPU merge failed (rc=${merge_rc}) for ${arm} step ${step}; cleaning tmp."
        rm -rf "${tmp_hf_dir}"
        continue
      fi
      rm -rf "${out_hf_dir}"
      mv "${tmp_hf_dir}" "${out_hf_dir}"
    fi

    echo "[live_upload] $(date -u +%FT%TZ) Uploading single HF checkpoint ${ckpt_name} -> ${MODELSCOPE_REPO}/${MODELSCOPE_SUBDIR}/hf_exports/${ckpt_name}"
    local up_rc=0
    "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" upload \
      --repo-id "${MODELSCOPE_REPO}" \
      --repo-subdir "${MODELSCOPE_SUBDIR}" \
      --hf-dir "${out_hf_dir}" \
      --commit-message "Live sync ${arm} step ${step} HF checkpoint" &
    _child_pid=$!
    wait "${_child_pid}" || up_rc=$?
    _child_pid=""
    if [[ "${up_rc}" -eq 0 ]]; then
      printf '%s\n' "${MODELSCOPE_REPO}" > "${done_marker}"
      echo "[live_upload] $(date -u +%FT%TZ) Live HF checkpoint sync succeeded for ${ckpt_name}."
    else
      echo "[live_upload][WARN] $(date -u +%FT%TZ) Live HF upload failed (rc=${up_rc}) for ${ckpt_name}; will retry next interval."
    fi
  done
}

start_live_upload_watcher() {
  local arm="$1"
  local arm_dir="$2"
  local arm_export_steps="${3:-}"
  local live_bundle="${OUT_ROOT}/webshop_3b_${arm}_s${SEED}_live_records.tar.gz"
  local state_file="${arm_dir}/.live_upload_last_fp"
  local log_file="${arm_dir}/live_upload.log"

  stop_live_upload_watcher
  if [[ "${DRY_RUN}" == "1" || "${LIVE_UPLOAD}" != "1" || -z "${MODELSCOPE_API_TOKEN:-}" || -z "${MODELSCOPE_REPO:-}" ]]; then
    return 0
  fi

  mkdir -p "${arm_dir}"
  echo "[live_upload] Starting non-blocking live watcher for ${arm} (interval=${LIVE_UPLOAD_INTERVAL}s, ckpts=${LIVE_UPLOAD_CKPTS}, repo=${MODELSCOPE_REPO}) -> ${log_file}"
  (
    set +e
    _child_pid=""
    _watcher_cleanup() {
      [[ -n "${_child_pid}" ]] && kill "${_child_pid}" 2>/dev/null || true
      exit 0
    }
    trap _watcher_cleanup TERM INT
    echo "[live_upload] $(date -u +%FT%TZ) Watcher started (pid=$$, arm=${arm}, interval=${LIVE_UPLOAD_INTERVAL}s, ckpts=${LIVE_UPLOAD_CKPTS}, repo=${MODELSCOPE_REPO})"
    while true; do
      sleep "${LIVE_UPLOAD_INTERVAL}" &
      _child_pid=$!
      wait "${_child_pid}" || break
      _child_pid=""
      _live_upload_once "${arm}" "${arm_dir}" "${live_bundle}" "${state_file}"
      _live_upload_ckpts_once "${arm}" "${arm_dir}" "${arm_export_steps}"
    done
  ) >> "${log_file}" 2>&1 &
  LIVE_UPLOAD_PID=$!
}

if [[ "${LIVE_UPLOAD_TEST_ONLY:-0}" == "1" ]]; then
  return 0 2>/dev/null || exit 0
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
    start_live_upload_watcher "${arm}" "${arm_dir}" "${arm_export_steps}"
    local train_rc=0
    "${PYTHON_BIN}" -m cord.launch train \
      "${common_args[@]}" \
      --steps "${arm_steps}" \
      --save-freq "${SAVE_FREQ}" \
      --test-freq "${TEST_FREQ}" \
      --train-batch-size "${TRAIN_BATCH_SIZE}" \
      --val-batch-size "${VAL_BATCH_SIZE}" \
      --rollout-n "${ROLLOUT_N}" \
      --logger "${LOGGER}" || train_rc=$?
    stop_live_upload_watcher
    if [[ "${train_rc}" -ne 0 ]]; then
      exit "${train_rc}"
    fi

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
        rm -rf "${out_hf_dir}.tmp"
        "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" merge \
          --actor-dir "${actor_dir}" \
          --out-dir "${out_hf_dir}.tmp"
        rm -rf "${out_hf_dir}"
        mv "${out_hf_dir}.tmp" "${out_hf_dir}"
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
    echo ">>> [UPLOAD] Uploading ${arm} bundle + remaining merged HF checkpoints -> ${MODELSCOPE_REPO}/${MODELSCOPE_SUBDIR}/ ..."
    local upload_args=(
      --repo-id "${MODELSCOPE_REPO}"
      --repo-subdir "${MODELSCOPE_SUBDIR}"
      --bundle-subdir "bundles"
      --bundle "${bundle}"
    )
    if [[ -d "${HF_ROOT}" ]]; then
      upload_args+=(--hf-root "${HF_ROOT}")
    fi
    if ! "${PYTHON_BIN}" "${EXPORT_UPLOAD_SCRIPT}" upload "${upload_args[@]}"; then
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
  echo " ModelScope target: ${MODELSCOPE_REPO}${MODELSCOPE_SUBDIR:+/${MODELSCOPE_SUBDIR}}"
fi
echo "============================================================"
