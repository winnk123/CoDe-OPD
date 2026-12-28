# Cov-OPSD: Conditional On-Policy Self-Distillation ("Distill the Difference")

Clean, apples-to-apples multi-turn Agentic RL + OPSD codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `WebShop` / `ALFWorld`).

- **Main method (`Cov-OPSD`)**: temperature-calibrated ($\tau = 2.5$) cross-state centering on action decision tokens (`cov_opsd_fixed`, `cov_opsd_adaptive` Scheme B RL-gated, `cov_opsd_partial`, `decision_mask_only`), keeping standard `Skill-SD` ($k_3$, $\lambda = 0.001$) on non-decision tokens.
- **Historical baselines & ablations preserved**: `pure_grpo`, `pure_opsd`, `skillsd_base`, `skillsd_cord`, `skillsd_code_local` (CoDe v1), `skillsd_code_causal` (CoDe v2), `ep_rsi`, and `E01–E10`.

---

## Turnkey Runbook: 8× NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7, PCIe 5.0)

Copy-paste **Steps 0 → 4** on a Linux **8× RTX PRO 6000 Blackwell (96GB, PCIe 5.0, no NVLink)** server. Every step is idempotent, runs preflight checks before touching training, and **automatically evaluates (`500×4`), exports HF weights (`Step 60 & 150`), packs `metrics.jsonl + evaluation/traces/*.jsonl`, and uploads to ModelScope after each completed arm**.

### Hardware Profile (`scripts/run_cov_opsd_pro6000.sh`)

| Setting | 3B (`Qwen2.5-3B-Instruct`) | 7B (`Qwen2.5-7B-Instruct`) | Notes |
| --- | :---: | :---: | --- |
| Default `TP` | **`2`** (override `TP=1` allowed) | **`2`** (`TP_7B=4` allowed) | `TP=2` aligns strictly with official `CORD` & 8×H200 baselines |
| `MICRO_BS` / `LOGPROB_MICRO_BS` | `4` / `8` | `2` / `4` | Per-GPU micro-batch; 8-GPU serial gives 32 rows/centering step |
| `GPU_MEM_UTIL` | `0.55` | `0.50` | Tuned for 96GB GDDR7 VRAM |
| FSDP Param / Optim Offload | `0` / `0` (8-GPU & `2×4`) | `0` / `0` (8-GPU), auto `1` / `1` (`2×4`) | Zero offload overhead on 8×96GB |
| PCIe / Blackwell NCCL | `NCCL_IB_DISABLE=1`, `NCCL_CUMEM_ENABLE=0` | Same | `verl` already sets `disable_custom_all_reduce=True`; set `NCCL_P2P_DISABLE=1` if host ACS hangs P2P |
| Expected Wall-Clock (WebShop, 150 steps + `500×4` eval) | **8-GPU serial `TP=2`**: `pure_grpo` `7.5–10h`, `skillsd/cov_opsd` `9.5–13.5h`/arm<br>**2 arms (`fixed + adaptive`)**: `19–27h` serial / `14–20h` (`PARALLEL_2X4=1`)<br>**`TP=1` throughput**: `6–8.5h`/arm | **8-GPU serial `TP=2`**: `18–26h`/arm | Conservative estimates accounting for 1.60 TB/s GDDR7 bandwidth & PCIe 5.0 |

### Step 0: Disk & Repository Setup
Ensure the target disk has **≥ 250 GiB free** (`df -h` — 64 GiB safety reserve + FSDP checkpoints + merged HF exports):
```bash
df -h /data
cd /data
git clone https://github.com/winnk123/Cov-OPSD.git
cd Cov-OPSD
```

### Step 1: Environment Check & Installation (Python 3.12 + PyTorch ≥ 2.8 `sm_120` + Java 11 + WebShop)
```bash
# Option A: create/reuse conda env 'cord'
bash scripts/setup_env_h200.sh
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Option B: install into an already-activated Blackwell Python/venv (requires java >= 11 on PATH)
# SKIP_CONDA=1 bash scripts/setup_env_h200.sh

# Dry-run verification (no GPUs touched):
DRY_RUN=1 MODELS_STR="Qwen/Qwen2.5-3B-Instruct" ARMS="cov_opsd_fixed cov_opsd_adaptive" bash scripts/run_cov_opsd_pro6000.sh
```
*(Note: `run_cov_opsd_pro6000.sh` automatically checks that PyTorch supports Blackwell `sm_120` before starting. If `flash-attn==2.8.3` is not preinstalled in the container image, building from source requires `nvcc >= 12.8`.)*

### Step 2: Launch on 8× RTX PRO 6000 Inside `tmux` (Per-Arm Auto-Eval & ModelScope Upload)
```bash
tmux new -s cov_opsd_pro6000
cd /data/Cov-OPSD
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Share one HuggingFace cache across all arms (preserved by cord/launch.py; avoids re-downloading per arm).
# Or point MODELS_STR directly to a pre-downloaded local model directory.
export HF_HOME="/data/hf_cache"
# Optional for Mainland China servers:
export HF_ENDPOINT="https://hf-mirror.com"

# Auto-upload after EVERY completed arm (summary bundle incl. evaluation/traces/*.jsonl + Step 60/150 HF weights):
# (Never commit tokens; auto-creates private ModelScope repo if missing.)
export MODELSCOPE_API_TOKEN="<paste-token-here>"
export MODELSCOPE_REPO="zcy12333/Cov-OPSD-WebShop-PRO6000-TP2"

# Option A (Recommended for 2-arm TP=2 verification: 8-GPU serial, 32-row centering, ~19-27h total):
MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
ARMS="cov_opsd_fixed cov_opsd_adaptive" \
bash scripts/run_cov_opsd_pro6000.sh

# Option B (Fastest 2-arm wall-clock: 2x4-GPU parallel on GPUs 0-3 & 4-7, TP=2, ~14-20h total):
# PARALLEL_2X4=1 MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
# ARMS="cov_opsd_fixed cov_opsd_adaptive" \
# bash scripts/run_cov_opsd_pro6000.sh

# Option C (Full 4-arm TP=2 aligned WebShop suite, ~36-50.5h serial / ~28-40h 2x4 parallel):
# MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
# ARMS="pure_grpo skillsd_base cov_opsd_fixed cov_opsd_adaptive" \
# bash scripts/run_cov_opsd_pro6000.sh

# Option D (All-in-one TP=1 PCIe throughput suite, ~23-32.5h for 4 arms — keep all compared arms on TP=1):
# TP=1 MODELS_STR="Qwen/Qwen2.5-3B-Instruct" \
# ARMS="pure_grpo skillsd_base cov_opsd_fixed cov_opsd_adaptive" \
# bash scripts/run_cov_opsd_pro6000.sh
```
*(If your host has PCIe ACS enabled and NCCL P2P hangs at initialization, prepend `NCCL_P2P_DISABLE=1` to the launch command. For ALFWorld, prepend `TASK=alfworld`.)*

### Step 3: Live Monitoring & Manual Re-Upload Recovery
```bash
# Watch per-step metrics (check actor/grad_norm, actor/cov_opsd_cond_loss, actor/cov_opsd_alpha, val/success_rate):
tail -f outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/cov_opsd_fixed/runs/train-*/metrics.jsonl

# Watch full training log (or slot_A_*.log / slot_B_*.log in PARALLEL_2X4=1 mode):
tail -f outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/cov_opsd_fixed/runs/train-*/run.log

# Resume after interruption (completed & verified arms are skipped automatically when RESUME_SKIP_DONE=1):
MODELS_STR="Qwen/Qwen2.5-3B-Instruct" ARMS="cov_opsd_fixed cov_opsd_adaptive" bash scripts/run_cov_opsd_pro6000.sh

# Retry only ModelScope upload if a network glitch happened after training finished:
python scripts/export_hf_and_upload.py upload \
  --repo-id "${MODELSCOPE_REPO}" \
  --bundle outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/cov_opsd_pro6000_qwen2.5-3b-instruct_webshop_tp2_s0_summary_bundle.tar.gz \
  --hf-root outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/hf_checkpoints
```

---

## Turnkey Execution Runbook (8× H200 — Historical Stage A & CoDe / EP-RSI)

Follow **Steps 0 → 4** in order on a Linux 8× H200 (141GB) server. Every step is idempotent and fails fast if anything is missing.

### Step 0: Disk & Repository Setup
Ensure the target partition has **≥ 200 GiB free disk space** (`df -h` — required for 64 GiB safety reserve + FSDP checkpoints + ~6 GiB HF exports per checkpoint):
```bash
df -h /data   # pick a partition with >= 200 GiB free
cd /data      # or your workspace root
git clone https://github.com/winnk123/Cov-OPSD.git
cd Cov-OPSD
```

### Step 1: One-Shot Environment Installation (Python 3.12 + Java 11 + WebShop + FlashAttn + ModelScope)
```bash
# Option A: create/reuse conda env 'cord' (Python 3.12 + OpenJDK 11 + all deps)
bash scripts/setup_env_h200.sh
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Option B: install directly into your already-activated Python/venv (requires java >= 11 on PATH)
# SKIP_CONDA=1 bash scripts/setup_env_h200.sh
```
*(Wait until `[ENV OK]` is printed. If `flash-attn==2.8.3` build fails due to missing `nvcc`, verify `nvcc --version` or install a matching prebuilt wheel.)*

### Step 2: Run Wave 1 Strictly Aligned 4-Arm Suite (`TP=2`, Inside `tmux`, ~20.5–24 Hours Single-Node / ~12–14 Hours on 2 Nodes)
`scripts/run_stage_a_h200.sh` uses the **official CORD Table 8 hardware defaults** (`TP=2`, `MICRO_BS=4`, `LOGPROB_MICRO_BS=4`, `GPU_MEM_UTIL=0.6`, `entropy_coeff=0.001` via upstream yaml, `SEED=0`, `SAVE_FREQ=30`) — strictly separated from earlier `TP=1` throughput runs — and runs **all stages per arm with immediate per-arm upload**:
1. Preflight checks (8 GPUs, ≥ 190 GiB disk, Python/Java/spaCy/ModelScope imports)
2. WebShop 1,000-product catalog download & Lucene index build (if not already present)
3. Unit tests on the H200 PyTorch/CUDA stack (`tests/test_code_projection.py` + `tests/test_ep_rsi_evolver.py`)
4. Per-arm 150-step training for `pure_grpo` (~4.2–5.0h), `skillsd_cord` (~6.0–6.8h), `skillsd_code_local` (~5.2–6.0h), `skillsd_code_causal` (~5.2–6.0h); saves Step `30, 60, 90, 120, 150` checkpoints and writes real-time `metrics.jsonl` including all 4 closed-loop probes
5. Final 500-goal × 4-pass (`T=0.4`) evaluation + `verify_deliverables.py` acceptance check
6. **Immediate per-arm archiving, HF export & private ModelScope upload** (triggered right after *each* completed arm finishes, preventing data loss on container preemption): updates `stage_a_h200_webshop_tp2_s0_summary_bundle.tar.gz` (< 10 MB, including `skills_step_*.json`) + exports Step `60` & `150` HF bf16 `safetensors` (~5.8 GB each) and uploads to ModelScope (`export_hf_and_upload.py` auto-creates the private repo if it does not yet exist).

```bash
tmux new -s code_opd_tp2
cd /data/Cov-OPSD
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Optional for Mainland China servers:
export HF_ENDPOINT=https://hf-mirror.com
# Optional if Qwen2.5-3B-Instruct is already downloaded locally:
# export MODEL=/path/to/Qwen2.5-3B-Instruct

# Recommended: upload TP=2 aligned runs to a dedicated private ModelScope repo
# (auto-created if missing; kept strictly separate from earlier H200-TP1 runs; never commit tokens):
export MODELSCOPE_API_TOKEN="<paste-token-here>"
export MODELSCOPE_REPO="<username>/CoDe-OPD-StageA-WebShop-TP2"

# Option 1 (Single 8x H200 node, ~20.5-24h total): run all 4 Wave 1 arms sequentially
# Default ARMS="pure_grpo skillsd_cord skillsd_code_local skillsd_code_causal"
bash scripts/run_stage_a_h200.sh

# Option 2 (Two 8x H200 nodes in parallel, ~11-13h wall-clock):
#   Node A: ARMS="pure_grpo skillsd_cord" bash scripts/run_stage_a_h200.sh
#   Node B: ARMS="skillsd_code_local skillsd_code_causal" bash scripts/run_stage_a_h200.sh

# Optional Wave 2 ablations or multi-seed runs:
# ARMS="skillsd_base skillsd_ent_bonus" bash scripts/run_stage_a_h200.sh
# SEED=1 ARMS="pure_grpo skillsd_cord skillsd_code_causal" bash scripts/run_stage_a_h200.sh
```

### Step 3: Run EP-RSI Dynamic Dual-Loop Arm (`ep_rsi`, ~5.4–6.2h) & Optional `rsi_naive` Ablation
- **Warm-start convention**: `ep_rsi` starts from the identical official `skills/webshop/` bank as $\mathcal{S}^{(0)}$ (preserving `general_skills.md`'s 15-rule initial capacity) so the only difference vs. `skillsd_code_causal` is outer-loop skill evolution every 30 steps (Steps `30, 60, 90, 120`).
- **Required auxiliary summarizer service (fail-fast enforced)**: `ep_rsi` / `rsi_naive` will **immediately error at startup** if `RSI_SUMMARIZER_API_BASE` is unset. Start a local OpenAI-compatible vLLM endpoint on a separate GPU or auxiliary node before launching:

```bash
# On an auxiliary GPU / node (example using Qwen2.5-32B-Instruct or Qwen2.5-7B-Instruct):
# vllm serve Qwen/Qwen2.5-32B-Instruct --host 0.0.0.0 --port 8000 --tensor-parallel-size 2

# On the 8x H200 training node:
export RSI_SUMMARIZER_API_BASE="http://<summarizer-host>:8000/v1"
export RSI_SUMMARIZER_MODEL="Qwen/Qwen2.5-32B-Instruct"

# Full EP-RSI (Causal-Group CoDe-OPD inner loop + contrastive novelty skill evolution & Delta_RSI admission/pruning):
ARMS="ep_rsi" bash scripts/run_stage_a_h200.sh

# Optional Naive RSI ablation (unprojected Skill-SD + unranked online summary without admission gate):
# ARMS="rsi_naive" bash scripts/run_stage_a_h200.sh
```
*(Every 30 steps — Steps 30, 60, 90, 120 — `EPRSIEvolver` updates `SkillProvider` in-place, saves `skills_step_<N>.json` snapshots inside `runs/train-*/rsi_skills/`, and logs `rsi/*` evolution metrics to `metrics.jsonl`.)*

### Step 4: Live Monitoring & Recovery
```bash
# Watch live per-step metrics (flushed every step)
tail -f outputs/h200_stage_a_tp2_webshop_s0/skillsd_code_causal/runs/train-*/metrics.jsonl

# Watch full training log
tail -f outputs/h200_stage_a_tp2_webshop_s0/skillsd_code_causal/runs/train-*/run.log
```
- To rerun a single arm (remove incomplete checkpoints of that arm first if retrying):
  `ARMS="skillsd_code_causal" bash scripts/run_stage_a_h200.sh`
- To retry only ModelScope upload after training & evaluation succeeded:
  ```bash
  python scripts/export_hf_and_upload.py upload \
    --repo-id "${MODELSCOPE_REPO}" \
    --bundle outputs/h200_stage_a_tp2_webshop_s0/stage_a_h200_webshop_tp2_s0_summary_bundle.tar.gz \
    --hf-root outputs/h200_stage_a_tp2_webshop_s0/hf_checkpoints
  ```

---

## Conditional OPSD (`Cov-OPSD`, "Distill the Difference") — 2-Model Turnkey Launch

`Cov-OPSD` applies decision-token conditional centering (`tau=2.5`) with **Scheme B Logit-Space RL-Gated Adaptive** blending (`cov_opsd_adaptive`), alongside Partial (`cov_opsd_partial`), Fixed (`cov_opsd_fixed`), Pure Cov-OPSD (`pure_cov_opsd`), and Pure OPSD (`pure_opsd`, `pg_loss_coef=0.0`) baselines.

### Supported Cov-OPSD & Baseline Arms (`--method`)

| Arm (`--method`) | GRPO (`pg_loss_coef`) | OPSD Mode | Centering (`cov_opsd_mode`) | Key Hyperparameters |
|---|---|---|---|---|
| `pure_grpo` | `1.0` | None (`recipe=none`) | N/A | Pure GRPO baseline |
| `pure_opsd` | `0.0` | Vanilla `Skill-SD` | None (`projection_mode=none`) | Pure OPSD baseline (no GRPO PG loss) |
| `skillsd_base` | `1.0` | Vanilla `Skill-SD` | None (`projection_mode=none`) | Vanilla GRPO + OPSD baseline |
| `cov_opsd_adaptive` | `1.0` | `Skill-SD` + `cov_opsd` | `adaptive` (Scheme B logit-space RL gate) | `tau=2.5`, `dec_coef=0.05`, `other_coef=0.001`, `top_k=64`, `max_dec=8` |
| `cov_opsd_partial` | `1.0` | `Skill-SD` + `cov_opsd` | `partial` (`alpha = 1 - beta`) | `tau=2.5`, `partial_beta=0.5` |
| `cov_opsd_fixed` | `1.0` | `Skill-SD` + `cov_opsd` | `fixed` (`alpha = 0.0`) | `tau=2.5` |
| `pure_cov_opsd` | `0.0` | `Skill-SD` + `cov_opsd` | `fixed` (`alpha = 0.0`) | Pure Conditional OPSD (`pg_loss_coef=0.0`) |

### Two-Model Hardware & Task Profiles (`scripts/run_cov_opsd_h200.sh`)

`scripts/run_cov_opsd_h200.sh` runs both **`Qwen/Qwen2.5-3B-Instruct`** and **`Qwen/Qwen2.5-7B-Instruct`** (overrideable via `MODELS_STR="..."`) into distinct per-model, per-task output directories (`outputs/h200_cov_opsd/<model-slug>_<task>_s<seed>/<arm>/`) with automatic model-size-aware hardware defaults:
- **3B profile** (`num_key_value_heads=2`): `TP=2`, `MICRO_BS=4`, `LOGPROB_MICRO_BS=4`, `GPU_MEM_UTIL=0.60`, `PARAM_OFFLOAD=0`, `LR=1e-6`, `KL=0.01`
- **7B profile** (`num_key_value_heads=4`): `TP=2` (or `TP_7B=4`), `MICRO_BS=2`, `LOGPROB_MICRO_BS=2`, `GPU_MEM_UTIL=0.55`, `PARAM_OFFLOAD=0` on 8×H200 (auto-`1` on ≤4 GPUs), `LR=1e-6`, `KL=0.01`
- **Task configs**: `TASK=webshop` (`max_prompt_length=4096`, `env.max_steps=15`, `mini_batch=64`, `skills/webshop`) and `TASK=alfworld` (`max_prompt_length=2048`, `env.max_steps=50`, `mini_batch=256`, `skills/alfworld`)

```bash
# 1. Dry-run both models (3B & 7B) x all default arms without touching GPUs:
DRY_RUN=1 bash scripts/run_cov_opsd_h200.sh

# 2. Launch 2-model H200 suite on WebShop (default ARMS="pure_grpo pure_opsd skillsd_base cov_opsd_fixed cov_opsd_adaptive"):
bash scripts/run_cov_opsd_h200.sh

# 2b. Optional 2x4-GPU parallel mode on 8x H200 (runs arms in pairs on GPUs 0-3 & 4-7, TP=2, auto-offload for 7B):
PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200.sh

# 2c. 2x8 H200 (16-GPU) multi-node launcher: dual_node (SPLIT_BY=model|task|arms, zero cross-node NCCL) or ray_16gpu:
NODE_RANK=0 PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200_2x8.sh   # Node 0: 3B on 8xH200 (2x4 parallel)
NODE_RANK=1 PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200_2x8.sh   # Node 1: 7B on 8xH200 (2x4 parallel)
# Or split by task / arms, or run single 16-GPU Ray job:
# SPLIT_BY=task NODE_RANK=0 bash scripts/run_cov_opsd_h200_2x8.sh  # Node 0: webshop | NODE_RANK=1: alfworld
# MODE=ray_16gpu bash scripts/run_cov_opsd_h200_2x8.sh             # Single 16-GPU job (trainer.nnodes=2, gpus=8)

# 3. Launch 2-model H200 suite on ALFWorld:
TASK=alfworld bash scripts/run_cov_opsd_h200.sh

# 4. Single-arm CLI dry-run via cord.launch:
python3 -m cord.launch train --task webshop --method cov_opsd_adaptive --model Qwen/Qwen2.5-7B-Instruct --micro-batch-size 2 --dry-run

# 5. 8x NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7, PCIe 5.0, no NVLink) launcher (default TP=2; set TP=1 for PCIe throughput):
DRY_RUN=1 bash scripts/run_cov_opsd_pro6000.sh
MODELS_STR="Qwen/Qwen2.5-3B-Instruct" ARMS="pure_grpo skillsd_base cov_opsd_fixed cov_opsd_adaptive" bash scripts/run_cov_opsd_pro6000.sh

# 6. Fast 4x RTX 4090D smoke test (GPUs 0-3 only, 2 steps per arm):
bash scripts/smoke_test_cov_opsd_4090.sh
```

---

## Experimental Design & Supported Arms (WebShop)

All OPSD arms share the exact same environment (`WebShop`), base model (`Qwen/Qwen2.5-3B-Instruct`), GRPO objective, and sampled-token `Skill-SD` ($k_3$, $\lambda = 0.001$) teacher supervision:

| Arm (`--method`) | OPSD Supervision | Gradient Projection | Outer-Loop Skill Evolution | Key Logged Metrics (`metrics.jsonl`) |
|---|---|---|---|---|
| `pure_grpo` | None ($\lambda=0$, skips teacher pass) | None (`none`) | N/A | `actor/entropy_loss`, closed-loop `rollout/*` & `grpo/*` probes |
| `skillsd_base` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | Frozen static | `actor/cord_distillation_loss`, `actor/actual_entropy_drift` |
| `skillsd_cord` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Parameter-level `CORD` (`cord`) | Frozen static | `actor/cord_cosine`, `actor/cord_projection_applied`, `actor/actual_entropy_drift` |
| `skillsd_code_local` *(alias `skillsd_code`)* | `Skill-SD` ($k_3$, $\lambda=0.001$) | Local one-sided `CoDe` v1 (`code`) | Frozen static | `actor/code_proj_tok_ratio`, `actor/code_removed_energy_ratio`, `actor/code_post_crush_energy_ratio` |
| `skillsd_code_causal` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Causal-Group `CoDe` v2 (`code_causal`) | Frozen static | All v1 metrics + `actor/code_causal_flux_neg_frac`, `actor/code_causal_only_intercept_frac`, `actor/causal_*` |
| `skillsd_ent_bonus` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None + stronger static entropy bonus (`0.005` vs upstream default `0.001`) | Frozen static | Static entropy regularization ablation |
| `ep_rsi` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Causal-Group `CoDe` v2 (`code_causal`) | Contrastive novelty + $\Delta_{\mathrm{RSI}}$ admission/pruning (every 30 steps) | All v2 metrics + `rsi/num_candidates`, `rsi/num_admitted`, `rsi/num_pruned`, `rsi/mean_delta_rsi` |
| `rsi_naive` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | Unranked online summary (no admission gate) | Naive RSI degradation baseline |

### Closed-Loop Rollout Distribution Probes (Logged Every Step Across All Arms)
- **Step 2 (Rollout Contraction)**: `rollout/group_unique_action_ratio`, `rollout/turn0_unique_action_ratio`, `rollout/early_stop_frac`
- **Step 3 (GRPO Advantage Degeneration)**: `grpo/zero_adv_group_frac`, `grpo/zero_adv_fail_frac`, `grpo/zero_adv_pass_frac`, `grpo/low_prob_pos_adv_frac`

### Strictly Aligned Hyperparameters (CORD Table 8 — WebShop)

| Setting | Value |
|---|---|
| Task / Env | `WebShop` (`use_small=True`, `human_goals=False`, `max_steps=15`, `history_length=2`, `max_prompt_length=4096`) |
| Base Model | `Qwen/Qwen2.5-3B-Instruct` |
| Hardware Profile | `GPUS=8`, `TP=2`, `MICRO_BS=4`, `LOGPROB_MICRO_BS=4`, `GPU_MEM_UTIL=0.6` (matches official `CORD-release`) |
| Teacher Supervision | Initial Skill Bank (`skills/webshop/`), sampled-token `Skill-SD` ($k_3$, ratio cap `2.0`, $\lambda = 0.001$) |
| RL Algorithm | `GRPO` (`train_batch_size=16`, `rollout_n=8`, `mini_batch=64`, `lr=1e-6`, `kl_loss_coef=0.01`, `low_var_kl`, `entropy_coeff=0.001` upstream default, `invalid_action_penalty_coef=0.1`) |
| Training & Checkpoints | `150` steps; validation every `5` steps (`128` fixed goals, `T=0.0`); checkpoints saved every `30` steps (`30, 60, 90, 120, 150`) |
| Final Evaluation | `500` held-out test goals (`manifests/webshop_test.json`), `4`-repeat stochastic eval (`T=0.4`) |

---

## Method Overview (`CoDe` v1 / v2 & `EP-RSI`)

For each response token $t$ with student logits $z_t$, probability distribution $q_t = \operatorname{softmax}(z_t)$, sampled token $y_t$, and local entropy gradient $h_t = \nabla_{z_t} H(q_t) = -q_t(\log q_t + H(q_t))$:

1. **Raw sampled-token logit update direction**: $d_t = c_t (e_{y_t} - q_t)$, where $c_t = -\partial \psi_t / \partial \log q_t(y_t)$.
2. **Unified Causal-Group Trajectory Entropy Gradient** (`verl/trainer/ppo/cord_utils.py`):
   $$\widehat{g}_t^C = h_t + a_{i,t}(e_{y_t} - q_t), \qquad a_{i,t} = G_{i,\tau,t}^{(\rho)} - c_{i,\tau}^{\mathrm{group}},$$
   where $G_{i,\tau,t}^{(\rho)}$ combines discounted within-turn remaining entropy and cross-turn future entropy (grouped by `traj_uid` and `turn_step`), and $c_{i,\tau}^{\mathrm{group}}$ is the within-prompt GRPO leave-one-out baseline grouped by `(uid, turn_step)`. Setting $a_{i,t} = 0$ recovers **Local CoDe v1** identically.
3. **One-sided non-entropy-crushing projection & exact memory-free scalar surrogate**:
   $$\gamma_t^C = \frac{\min(0,\, d_t^\top \widehat{g}_t^C)}{\|\widehat{g}_t^C\|^2 + \varepsilon} \le 0, \qquad \tilde{\psi}_t^C = -\operatorname{sg}(c_t - \gamma_t^C a_{i,t})\,\log q_t(y_t) + \operatorname{sg}(\gamma_t^C)\,H(q_t),$$
   yielding the exact projected logit gradient $-\tilde{d}_t^C = -(d_t - \gamma_t^C \widehat{g}_t^C)$ in a **single** actor forward/backward pass with zero extra full-vocabulary autograd memory.
4. **EP-RSI Outer Loop** (`verl/trainer/ppo/ep_rsi_evolver.py`): every 30 steps, extracts high-novelty contrastive success/failure fork pairs and persistent `0/G` failures, summarizes atomic conditional rules, and gates admission/pruning via exploration-weighted contrastive gain $\Delta_{\mathrm{RSI}}$ on held-out trajectories.

---

## Deliverables & Acceptance Criteria

Every completed arm (`outputs/h200_stage_a_tp2_webshop_s<SEED>/<method>/`) must pass `scripts/verify_deliverables.py`:
1. `runs/train-*/metrics.jsonl`: `150` training steps (`step=1..150`), all finite, no `storage-stop.json`; `skillsd_code_*` / `ep_rsi` have `actor/code_post_crush_energy_ratio < 1e-4` and closed-loop probes present.
2. `runs/evaluate-*/evaluation/summary.json` & `per_pass.json`: `num_passes == 4` on `500` held-out WebShop goals.
3. `stage_a_h200_webshop_tp2_s<SEED>_summary_bundle.tar.gz` (< 10 MB, including `skills_step_*.json` for RSI arms) + merged HF bf16 weights `hf_checkpoints/webshop_<method>_s<SEED>_step_{60,150}/` (~5.8 GB each) uploaded per arm to the private ModelScope repo.

*(Optional: for 8× RTX A6000 48GB, run `NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 TP=1 MICRO_BS=4 LOGPROB_MICRO_BS=8 bash scripts/run_stage_a.sh <method>`; for ALFWorld instead of WebShop, set `TASK=alfworld`.)*

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
