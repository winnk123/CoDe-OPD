# Cov-OPSD: Conditional On-Policy Self-Distillation ("Distill the Difference")

Clean, apples-to-apples multi-turn Agentic RL + OPSD codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `WebShop` / `ALFWorld`).

**Core idea**: On-Policy Self-Distillation (OPSD) in multi-turn agents lacks group-wise positive/negative cancellation at action decision tokens, causing a state-independent shared bias gradient $\bar\delta_k^\tau \bar h^\top$ to accumulate at the readout layer and lock the policy into repetitive actions. `Cov-OPSD` keeps standard `Skill-SD` ($k_3$, $\lambda = 0.001$) on non-decision tokens and applies temperature-calibrated ($\tau = 2.5$) cross-state centering strictly on action decision tokens:

$$\delta_i^\tau = p_{S,i}^\tau - p_{T,i}^\tau, \qquad \tilde\delta_i = (\delta_i^\tau - \bar\delta_k^\tau) + \alpha_k \bar\delta_k^\tau, \qquad \mathcal{L}_{\mathrm{cond}} = \frac{\tau}{N}\sum_{i} \langle \operatorname{sg}(\tilde\delta_i),\, z_{S,i} \rangle$$

- **`cov_opsd_fixed`**: $\alpha_k = 0$ (removes the full cross-state shared residual $\bar\delta_k^\tau$).
- **`cov_opsd_adaptive` (Scheme B, RL-Gated)**: $\alpha_k = \max(0,\, \cos(\bar\delta_k^\tau, \bar r_k))$ where $\bar r_k$ is the group-mean unclipped GRPO logit gradient (falls back to $\alpha_k = 0$ on zero-variance groups).

---

## Supported Arms (`--method`)

| Arm (`--method`) | GRPO (`pg_loss_coef`) | OPSD Mode | Centering (`cov_opsd_mode`) | Key Hyperparameters |
| --- | :---: | --- | --- | --- |
| `pure_grpo` | `1.0` | None (`recipe=none`) | N/A | Pure GRPO baseline |
| `skillsd_base` | `1.0` | Vanilla `Skill-SD` | None (`projection_mode=none`) | Standard GRPO + OPSD baseline |
| `cov_opsd_fixed` | `1.0` | `Skill-SD` + `cov_opsd` | `fixed` ($\alpha_k = 0$) | `tau=2.5`, `dec_coef=0.05`, `other_coef=0.001`, `top_k=64`, `max_dec=8` |
| `cov_opsd_adaptive` | `1.0` | `Skill-SD` + `cov_opsd` | `adaptive` (Scheme B RL gate) | `tau=2.5`, `dec_coef=0.05`, `other_coef=0.001`, `top_k=64`, `max_dec=8` |
| `cov_opsd_partial` | `1.0` | `Skill-SD` + `cov_opsd` | `partial` ($\alpha_k = 1 - \beta$) | `tau=2.5`, `partial_beta=0.5` |
| `decision_mask_only` | `1.0` | `Skill-SD` + `cov_opsd` | `fixed` (`dec_coef=0.0`) | Ablation: masks OPSD on decision tokens |
| `pure_opsd` | `0.0` | Vanilla `Skill-SD` | None | Pure OPSD baseline (no GRPO loss) |
| `pure_cov_opsd` | `0.0` | `Skill-SD` + `cov_opsd` | `fixed` ($\alpha_k = 0$) | Pure Conditional OPSD (no GRPO loss) |

---

## Turnkey Runbook: 8× NVIDIA RTX PRO 6000 Blackwell (96GB GDDR7, PCIe 5.0)

Copy-paste **Steps 0 → 3** on a Linux **8× RTX PRO 6000 Blackwell (96GB, PCIe 5.0, no NVLink)** server. Every completed arm automatically runs `500×4` evaluation (`T=0.4`), verifies deliverables, merges `Step 60` & `Step 150` HF bf16 weights, packs `metrics.jsonl + summary.json + evaluation/traces/*.jsonl`, and uploads to ModelScope.

### Hardware Profile (`scripts/run_cov_opsd_pro6000.sh`)

| Setting | 3B (`Qwen2.5-3B-Instruct`) | 7B (`Qwen2.5-7B-Instruct`) | Notes |
| --- | :---: | :---: | --- |
| Default `TP` | **`2`** (`TP=1` optional) | **`2`** (`TP_7B=4` optional) | `TP=2` strictly aligns with official `CORD` & 8×H200 baselines |
| `MICRO_BS` / `LOGPROB_MICRO_BS` | `4` / `8` | `2` / `4` | 8-GPU serial gives 32 rows per cross-state centering step |
| `GPU_MEM_UTIL` | `0.55` | `0.50` | Tuned for 96GB GDDR7 VRAM |
| FSDP Param / Optim Offload | `0` / `0` (8-GPU & `2×4`) | `0` / `0` (8-GPU), auto `1` / `1` (`2×4`) | Zero offload on 8×96GB |
| PCIe / Blackwell NCCL | `NCCL_IB_DISABLE=1`, `NCCL_CUMEM_ENABLE=0` | Same | `verl` already sets `disable_custom_all_reduce=True`; add `NCCL_P2P_DISABLE=1` if host PCIe ACS hangs P2P |
| Estimated Wall-Clock (WebShop, 150 steps + `500×4` eval) | **8-GPU serial `TP=2`**: `pure_grpo` `7.5–10h`, `skillsd/cov_opsd` `9.5–13.5h`/arm<br>**2 arms (`fixed + adaptive`)**: `19–27h` serial / `14–20h` (`PARALLEL_2X4=1`)<br>**`TP=1` throughput**: `6–8.5h`/arm | **8-GPU serial `TP=2`**: `18–26h`/arm | Conservative estimates based on 1.60 TB/s GDDR7 bandwidth & PCIe 5.0 |

### Step 0: Disk & Repository Setup
Ensure the target disk has **≥ 250 GiB free** (`df -h` — 64 GiB safety reserve + FSDP checkpoints + merged HF exports):
```bash
df -h /data
cd /data
git clone https://github.com/winnk123/Cov-OPSD.git
cd Cov-OPSD
```

### Step 1: Environment Installation & Dry-Run Check
```bash
# Option A: create/reuse conda env 'cord' (Python 3.12 + OpenJDK 11 + torch 2.8 + vllm 0.11 + WebShop + ModelScope)
bash scripts/setup_env_h200.sh
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Option B: install into an already-activated Blackwell Python/venv (requires java >= 11 on PATH)
# SKIP_CONDA=1 bash scripts/setup_env_h200.sh

# Dry-run verification (no GPUs touched):
DRY_RUN=1 MODELS_STR="Qwen/Qwen2.5-3B-Instruct" ARMS="cov_opsd_fixed cov_opsd_adaptive" bash scripts/run_cov_opsd_pro6000.sh
```
*(Note: `run_cov_opsd_pro6000.sh` automatically verifies Blackwell `sm_120` support in PyTorch before launching. Building `flash-attn==2.8.3` from source requires `nvcc >= 12.8` if not preinstalled.)*

### Step 2: Launch Inside `tmux` (Per-Arm Auto-Eval & ModelScope Upload)
```bash
tmux new -s cov_opsd_pro6000
cd /data/Cov-OPSD
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Share one HuggingFace cache across all arms (or set MODELS_STR to a local model directory):
export HF_HOME="/data/hf_cache"
# Optional for Mainland China servers:
export HF_ENDPOINT="https://hf-mirror.com"

# Auto-upload after EVERY completed arm (summary bundle incl. evaluation/traces/*.jsonl + Step 60/150 HF weights):
export MODELSCOPE_API_TOKEN="<paste-token-here>"
export MODELSCOPE_REPO="zcy12333/Cov-OPSD-WebShop-PRO6000-TP2"

# Option A (Recommended 2-arm TP=2 run: 8-GPU serial, 32-row centering, ~19-27h total):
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
*(If host PCIe ACS hangs NCCL P2P, prepend `NCCL_P2P_DISABLE=1`. For ALFWorld, prepend `TASK=alfworld`.)*

### Step 3: Live Monitoring & Recovery
```bash
# Watch per-step metrics (actor/grad_norm, actor/cov_opsd_cond_loss, actor/cov_opsd_alpha, val/success_rate):
tail -f outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/cov_opsd_fixed/runs/train-*/metrics.jsonl

# Watch training log (or slot_A_*.log / slot_B_*.log in PARALLEL_2X4=1 mode):
tail -f outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/cov_opsd_fixed/runs/train-*/run.log

# Resume after interruption (verified completed arms are skipped automatically via RESUME_SKIP_DONE=1):
MODELS_STR="Qwen/Qwen2.5-3B-Instruct" ARMS="cov_opsd_fixed cov_opsd_adaptive" bash scripts/run_cov_opsd_pro6000.sh

# Retry only ModelScope upload:
python scripts/export_hf_and_upload.py upload \
  --repo-id "${MODELSCOPE_REPO}" \
  --bundle outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/cov_opsd_pro6000_qwen2.5-3b-instruct_webshop_tp2_s0_summary_bundle.tar.gz \
  --hf-root outputs/pro6000_cov_opsd/qwen2.5-3b-instruct_webshop_s0/hf_checkpoints
```

---

## Other Hardware Launchers (8× H200 / 2×8 H200 / 4× 4090D Smoke Test)

```bash
# 1. 8x H200 (141GB NVLink) — 3B & 7B WebShop (~5-6.2h/arm for 3B, ~10-13h/arm for 7B):
bash scripts/run_cov_opsd_h200.sh

# 2. 8x H200 2x4-GPU parallel mode (GPUs 0-3 & 4-7, TP=2):
PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200.sh

# 3. 2x8 H200 (16-GPU) dual-node split (zero cross-node NCCL) or single 16-GPU Ray job:
NODE_RANK=0 PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200_2x8.sh   # Node 0: 3B
NODE_RANK=1 PARALLEL_2X4=1 bash scripts/run_cov_opsd_h200_2x8.sh   # Node 1: 7B

# 4. ALFWorld suite on 8x H200 or 8x PRO 6000:
TASK=alfworld bash scripts/run_cov_opsd_pro6000.sh

# 5. Fast 4x RTX 4090D smoke test (2 steps per arm):
bash scripts/smoke_test_cov_opsd_4090.sh
```

---

## Aligned Hyperparameters & Deliverables

| Setting | WebShop | ALFWorld |
| --- | --- | --- |
| Environment | `WebShop` (`use_small=True`, `human_goals=False`, `max_steps=15`, `history_length=2`) | `ALFWorld` (`max_steps=50`, `history_length=2`) |
| Prompt / Response Len | `4096` / `512` | `2048` / `512` |
| RL Algorithm | `GRPO` (`train_batch_size=16`, `rollout_n=8`, `mini_batch=64`, `lr=1e-6`, `kl_loss_coef=0.01`, `low_var_kl`, `entropy_coeff=0.001`) | Same (`mini_batch=256`) |
| Teacher Supervision | Frozen `skills/webshop/`, `Skill-SD` ($k_3$, ratio cap `2.0`, $\lambda_{\text{other}}=0.001$) | Frozen `skills/alfworld/` |
| Training & Eval | `150` steps; val every `5` steps (`128` fixed goals, `T=0.0`); final eval `500` goals × `4` passes (`T=0.4`) | `150` steps; final eval `128` goals × `4` passes (`T=0.4`) |

Every completed arm must pass `scripts/verify_deliverables.py`:
1. `runs/train-*/metrics.jsonl`: `150` finite training steps, no `storage-stop.json`, `actor/cov_opsd_alpha` & `actor/cov_opsd_dec_count` present for `cov_opsd_*` arms;
2. `checkpoints/global_step_{60,150}/actor`: complete FSDP shards + merged HF bf16 `safetensors`;
3. `runs/evaluate-*/evaluation/{summary.json,per_pass.json,traces/*.jsonl}`: `4`-pass evaluation results & raw traces bundled into `*_summary_bundle.tar.gz`.

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
