#!/usr/bin/env bash
# Turnkey 2x8 H200 (16-GPU) Multi-Node Launcher for Conditional OPSD (Cov-OPSD).
#
# Supports BOTH standard 2x8 H200 cluster modes:
#   1. MODE=dual_node (default, zero cross-node NCCL friction):
#      Launch independently on Node 0 (NODE_RANK=0) and Node 1 (NODE_RANK=1) with SPLIT_BY:
#        - SPLIT_BY=model (default): Node 0 -> Qwen2.5-3B-Instruct, Node 1 -> Qwen2.5-7B-Instruct
#                                    (combine with PARALLEL_2X4=1 to run 4 arms concurrently across 16 GPUs!)
#        - SPLIT_BY=task           : Node 0 -> webshop, Node 1 -> alfworld
#        - SPLIT_BY=arms           : splits ARMS cleanly into Node 0 (first half) & Node 1 (second half)
#                                    with non-colliding per-node OUT_ROOT_BASE.
#   2. MODE=ray_16gpu:
#      Single 16-GPU Ray job (NNODES=2, GPUS=8, passes trainer.nnodes=2 via cord.launch --nnodes 2).
#      Run on the Ray head node after starting the 2-node Ray cluster (`ray start --head` / `ray start --address=...`).
#
# Examples:
#   # Dual-node split by model (default) + 2x4 parallel (4 concurrent arms across 2x8 H200):
#   NODE_RANK=0 PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200_2x8.sh
#   NODE_RANK=1 PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200_2x8.sh
#
#   # Dual-node split by task (WebShop on Node 0, ALFWorld on Node 1):
#   SPLIT_BY=task NODE_RANK=0 bash scripts/run_cov_opsd_h200_2x8.sh
#   SPLIT_BY=task NODE_RANK=1 bash scripts/run_cov_opsd_h200_2x8.sh
#
#   # Dual-node split by arms:
#   SPLIT_BY=arms NODE_RANK=0 bash scripts/run_cov_opsd_h200_2x8.sh
#   SPLIT_BY=arms NODE_RANK=1 bash scripts/run_cov_opsd_h200_2x8.sh
#
#   # Single 16-GPU Ray job (NNODES=2, GPUS=8):
#   MODE=ray_16gpu bash scripts/run_cov_opsd_h200_2x8.sh
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
REPO_ROOT="$(pwd)"

MODE="${MODE:-dual_node}"
NODE_RANK="${NODE_RANK:-0}"
SPLIT_BY="${SPLIT_BY:-model}"
export DRY_RUN="${DRY_RUN:-0}"
export SEED="${SEED:-0}"
export ARMS="${ARMS:-pure_grpo pure_opsd skillsd_base cov_opsd_adaptive cov_opsd_partial}"
export PARALLEL_2X4="${PARALLEL_2X4:-0}"

MODEL_NODE0="${MODEL_NODE0:-Qwen/Qwen2.5-3B-Instruct}"
MODEL_NODE1="${MODEL_NODE1:-Qwen/Qwen2.5-7B-Instruct}"

case "${MODE}" in
  dual_node)
    if [[ "${NODE_RANK}" != "0" && "${NODE_RANK}" != "1" ]]; then
      echo "ERROR: MODE=dual_node requires NODE_RANK=0 or NODE_RANK=1, got '${NODE_RANK}'." >&2
      exit 1
    fi
    export NNODES=1
    export GPUS="${GPUS:-8}"

    case "${SPLIT_BY}" in
      model)
        if [[ "${NODE_RANK}" == "0" ]]; then
          export MODELS_STR="${MODEL_NODE0}"
        else
          export MODELS_STR="${MODEL_NODE1}"
        fi
        export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/h200_cov_opsd_2x8}"
        ;;
      task)
        if [[ "${NODE_RANK}" == "0" ]]; then
          export TASK="webshop"
        else
          export TASK="alfworld"
        fi
        export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/h200_cov_opsd_2x8}"
        ;;
      arms)
        # Split ARMS cleanly across Node 0 (first ceil(N/2)) and Node 1 (remaining floor(N/2)).
        # Default 5 arms -> Node 0: "pure_grpo pure_opsd skillsd_base", Node 1: "cov_opsd_adaptive cov_opsd_partial".
        # shellcheck disable=SC2206
        _ALL_ARMS=(${ARMS})
        _N="${#_ALL_ARMS[@]}"
        _MID=$(( (_N + 1) / 2 ))
        if [[ "${NODE_RANK}" == "0" ]]; then
          export ARMS="${NODE0_ARMS:-${_ALL_ARMS[*]:0:_MID}}"
        else
          export ARMS="${NODE1_ARMS:-${_ALL_ARMS[*]:_MID}}"
        fi
        if [[ -z "${ARMS// /}" ]]; then
          echo "ERROR: SPLIT_BY=arms resulted in empty ARMS for NODE_RANK=${NODE_RANK}." >&2
          exit 1
        fi
        export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/h200_cov_opsd_2x8/node${NODE_RANK}}"
        ;;
      *)
        echo "ERROR: Unsupported SPLIT_BY='${SPLIT_BY}'. Supported: model, task, arms." >&2
        exit 1
        ;;
    esac

    echo "============================================================"
    echo " 2x8 H200 Launcher — MODE=dual_node (NODE_RANK=${NODE_RANK}, SPLIT_BY=${SPLIT_BY})"
    echo "   MODELS_STR   : ${MODELS_STR:-Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct}"
    echo "   TASK         : ${TASK:-webshop}"
    echo "   ARMS         : ${ARMS}"
    echo "   PARALLEL_2X4 : ${PARALLEL_2X4}"
    echo "   OUT_ROOT_BASE: ${OUT_ROOT_BASE}"
    echo "============================================================"
    exec bash "${REPO_ROOT}/scripts/run_cov_opsd_h200.sh"
    ;;

  ray_16gpu)
    export NNODES="${NNODES:-2}"
    export GPUS="${GPUS:-8}"
    export PARALLEL_2X4=0
    export OUT_ROOT_BASE="${OUT_ROOT_BASE:-${REPO_ROOT}/outputs/h200_cov_opsd_ray16}"

    echo "============================================================"
    echo " 2x8 H200 Launcher — MODE=ray_16gpu (NNODES=${NNODES}, GPUS=${GPUS}/node = $((NNODES * GPUS)) GPUs)"
    echo "   MODELS_STR   : ${MODELS_STR:-Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct}"
    echo "   TASK         : ${TASK:-webshop}"
    echo "   ARMS         : ${ARMS}"
    echo "   OUT_ROOT_BASE: ${OUT_ROOT_BASE}"
    echo "============================================================"
    exec bash "${REPO_ROOT}/scripts/run_cov_opsd_h200.sh"
    ;;

  *)
    echo "ERROR: Unsupported MODE='${MODE}'. Supported: dual_node, ray_16gpu." >&2
    exit 1
    ;;
esac
