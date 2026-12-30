# WebShop 3B Two-Arm Diagnostic Experiment: Neutral-Filler Teacher & Step-60 Plasticity Continuation

Clean, single-variable multi-turn Agentic RL + OPSD experiment codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `WebShop`), configured for **8× NVIDIA H200 (141GB NVLink)** and **8× NVIDIA RTX PRO 6000 Blackwell (96GB PCIe 5.0)** with ModelScope upload target **`zcy12333/CoDe-OPD-StageA-WebShop`**.

---

## Active Two-Arm Experiment Design (Strictly Single-Variable)

| Arm (`--method`) | Purpose | Start Model | Optimizer State | Steps (`save_freq`) | OPSD (`recipe` / `teacher_skill_mode`) | Final Eval |
| --- | --- | --- | --- | :---: | --- | --- |
| **`grpo_opsd_filler`** | **Arm 1 — Neutral-Filler Teacher Control** | Bare `Qwen/Qwen2.5-3B-Instruct` | Fresh AdamW (`resume_mode=disable`) | `0 → 150` (`30` → exports `30/60/90/120/150`) | `skillsd` / **`filler`** (`\|tok_diff\| ≤ 2` neutral encyclopedia prose) | `500 × 4`, `T=0.4` |
| **`arm2_s60_to_grpo`** | **Arm 2 — Step-60 Plasticity Continuation** | Merged HF `webshop_cov_opsd_3b_skillsd_base_step60` | Fresh AdamW (`resume_mode=disable`) | `90` = Steps `61 → 150` (`30` → exports `30/60/90`) | `none` (OPSD completely disabled; pure GRPO) | `500 × 4`, `T=0.4` |

### Exact Per-Item Diff vs Reference Baselines

1. **`grpo_opsd_filler` vs `skillsd_base`**:
   - **ONLY change**: `+algorithm.cord.teacher_skill_mode="filler"` (replaces `skill_text` matched from `skills/webshop/*.md` with length-matched neutral non-WebShop encyclopedia prose via `FillerMatcher`, asserting `|filler_tok_diff| <= 2` per turn and wrapping in the exact same `[Privileged Skill Information]\n{filler}\n\n{student_prompt}` prefix; logs `actor/teacher_skill_filler=1.0` and `actor/teacher_filler_max_tok_diff`).
   - **100% identical**: `seed=0`, `train_batch_size=16`, `env.rollout.n=8`, `ppo_mini_batch_size=64`, `lr=1e-6`, `kl_loss_coef=0.01`, `kl_loss_type=low_var_kl`, `invalid_action_penalty_coef=0.1`, `max_steps=15`, `history_length=2`, `max_prompt_length=4096`, `max_response_length=512`, `total_epochs=150`, `save_freq=30`, `test_freq=10`, `cord.recipe="skillsd"`, `cord.projection_mode="none"`, `rsi.enabled=False`, `save_val_traces=True`, official `500 × 4` (`T=0.4`) final eval.

2. **`arm2_s60_to_grpo` vs `pure_grpo`**:
   - **ONLY changes**:
     - `actor_rollout_ref.model.path`: merged HF checkpoint `webshop_cov_opsd_3b_skillsd_base_step60` (auto-downloaded and verified from ModelScope `zcy12333/CoDe-OPD-StageA-SearchQA-A800`, path `webshop_cov_opsd_3b_s0_09e3e55/hf_exports/webshop_cov_opsd_3b_skillsd_base_step60` unless `ARM2_S60_MODEL_PATH` is explicitly set);
     - `trainer.total_epochs=90` (Steps `61 → 150`, saving steps `30/60/90` corresponding to total steps `90/120/150`).
   - **Fresh AdamW**: `trainer.resume_mode=disable` guarantees optimizer moments are 100% cleared from zero.
   - **Reference Policy Note**: `actor_rollout_ref.ref` loads from `actor_rollout_ref.model.path` (`webshop_cov_opsd_3b_skillsd_base_step60`), i.e., standard pure GRPO KL-anchored to the starting checkpoint of the continuation.
   - **100% identical**: `cord.recipe="none"`, `cord.projection_mode="none"`, `rsi.enabled=False`, `seed=0`, `train_batch_size=16`, `env.rollout.n=8`, `ppo_mini_batch_size=64`, `lr=1e-6`, `kl_loss_coef=0.01`, `kl_loss_type=low_var_kl`, `invalid_action_penalty_coef=0.1`, `max_steps=15`, `history_length=2`, `max_prompt_length=4096`, `max_response_length=512`, `save_freq=30`, `test_freq=10`, `save_val_traces=True`, official `500 × 4` (`T=0.4`) final eval.

---

## Hardware Profiles & Conservative Runtime Estimates

| Setting | Default / `PROFILE=auto` & `PROFILE=pro6000`<br>(8× RTX PRO 6000 96GB PCIe 5.0) | Optional `PROFILE=h200`<br>(8× H200 141GB NVLink) |
| --- | :---: | :---: |
| `GPUS` / `TP` | `8` / **`1`** (zero PCIe TP all-reduce overhead) | `8` / **`1`** |
| `MICRO_BS` / `LOGPROB_MICRO_BS` | `4` / `8` (global micro=`32`, divides `mini_bs=64`) | `8` / `16` (global micro=`64`) |
| `GPU_MEM_UTIL` | `0.55` | `0.65` |
| `PARAM_OFFLOAD` / `OPTIMIZER_OFFLOAD` | `0` (`false`) / `0` (`false`) | `0` (`false`) / `0` (`false`) |
| NCCL | `NCCL_IB_DISABLE=1`, `NCCL_CUMEM_ENABLE=0` (auto-detected) | NVLink default (`NCCL_CUMEM_ENABLE=0`) |
| Est. `grpo_opsd_filler` (150 steps + `500×4` eval) | **~11–16.5 hours** (~4.0–6.0 min/step) | **~7–11 hours** (~2.5–4.0 min/step) |
| Est. `arm2_s60_to_grpo` (90 steps + `500×4` eval) | **~5–8 hours** (~3.0–4.8 min/step) | **~3.5–5.5 hours** (~2.0–3.2 min/step) |
| **Est. Combined 2-Arm Wall-Clock** | **~16–24.5 hours** | **~10.5–16.5 hours** |

*Estimates are conservatively anchored to measured WebShop 3B step times (4× A800 `skillsd_base` ~648 s/step; 8× H200 `pure_grpo` ~2–3 min/step) and HBM3e NVLink (4.8 TB/s) vs GDDR7 PCIe 5.0 (1.6 TB/s) bandwidth/interconnect ratios.*

---

## Turnkey Runbook (Copy-Paste)

### Step 0: Disk & Repository Setup
Ensure the target disk has **≥ 260 GiB free** (`df -h` — covers 5 + 3 FSDP checkpoints, 8 merged HF bf16 exports, shared caches, and the 64 GiB storage-monitor safety reserve):
```bash
df -h /data
cd /data
git clone https://github.com/winnk123/Cov-OPSD.git
cd Cov-OPSD
```

### Step 1: Environment Installation & Bare Zero-Env Dry-Run Verification
```bash
# Option A: create/reuse conda env 'cord' (Python 3.12 + OpenJDK 11 + torch + vllm + WebShop + ModelScope)
bash scripts/setup_env_h200.sh
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Option B: install into an already-activated Python/venv (requires java >= 11 on PATH)
# SKIP_CONDA=1 bash scripts/setup_env_h200.sh

# Mandatory zero-env bare dry-run check (no GPUs or network touched):
DRY_RUN=1 bash scripts/run_webshop_filler_and_plasticity.sh
```

### Step 2: Launch Inside `tmux` (Per-Arm Auto-Eval, HF Export & ModelScope Upload)
```bash
tmux new -s webshop_two_arm
cd /data/Cov-OPSD
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Reuse shared caches across both arms (never re-downloads Qwen2.5-3B or arm2_s60):
export HF_HOME="/data/hf_cache"
export MODELSCOPE_CACHE="/data/modelscope_cache"
# Optional for Mainland China servers:
# export HF_ENDPOINT="https://hf-mirror.com"

# ModelScope token & upload target (MODELSCOPE_API_TOKEN or MODELSCOPE_TOKEN accepted;
# MODELSCOPE_REPO defaults to zcy12333/CoDe-OPD-StageA-WebShop; periodic live sync defaults to every 600s):
export MODELSCOPE_API_TOKEN="<paste-token-here>"   # or export MODELSCOPE_TOKEN="<paste-token-here>"
export MODELSCOPE_REPO="zcy12333/CoDe-OPD-StageA-WebShop"
# Optional live-upload tuning (enabled by default during training; uploads lightweight records
# and CPU-merges/uploads completed HF checkpoints serially without blocking training):
# export LIVE_UPLOAD=1
# export LIVE_UPLOAD_INTERVAL=600
# export LIVE_UPLOAD_CKPTS=1

# Optional: if webshop_cov_opsd_3b_skillsd_base_step60 is already downloaded locally, point to it:
# export ARM2_S60_MODEL_PATH="/data/models/webshop_cov_opsd_3b_skillsd_base_step60"

# Run both arms sequentially on 8x RTX PRO 6000 or 8x H200 (auto-detects NCCL profile):
bash scripts/run_webshop_filler_and_plasticity.sh

# Optional on 8x H200 for higher throughput (MICRO_BS=8, LOGPROB_MICRO_BS=16, GPU_MEM_UTIL=0.65):
# PROFILE=h200 bash scripts/run_webshop_filler_and_plasticity.sh
```
*(If a PCIe host with ACS hangs NCCL P2P on RTX PRO 6000, prepend `NCCL_P2P_DISABLE=1`.)*

### Step 3: Live Monitoring, Verification & Recovery
```bash
# Watch Arm 1 per-step metrics (verify actor/teacher_skill_filler=1.0, actor/teacher_filler_max_tok_diff<=2):
tail -f outputs/webshop_filler_plasticity/qwen2.5-3b-instruct_webshop_s0/grpo_opsd_filler/runs/train-*/metrics.jsonl

# Watch periodic live-upload watcher log (syncs records + completed HF checkpoints every 600s):
tail -f outputs/webshop_filler_plasticity/qwen2.5-3b-instruct_webshop_s0/grpo_opsd_filler/live_upload.log

# Watch Arm 2 per-step metrics:
tail -f outputs/webshop_filler_plasticity/qwen2.5-3b-instruct_webshop_s0/arm2_s60_to_grpo/runs/train-*/metrics.jsonl

# Resume after interruption (verified completed arms are skipped automatically via RESUME_SKIP_DONE=1):
bash scripts/run_webshop_filler_and_plasticity.sh

# Manual ModelScope upload retry (default --repo-id is zcy12333/CoDe-OPD-StageA-WebShop):
python scripts/export_hf_and_upload.py upload \
  --repo-id zcy12333/CoDe-OPD-StageA-WebShop \
  --repo-subdir webshop_filler_plasticity_3b_s0 \
  --bundle-subdir bundles \
  --bundle outputs/webshop_filler_plasticity/qwen2.5-3b-instruct_webshop_s0/webshop_3b_grpo_opsd_filler_s0_summary_bundle.tar.gz \
  --hf-root outputs/webshop_filler_plasticity/qwen2.5-3b-instruct_webshop_s0/hf_checkpoints
```

---

## Deliverables Verified & Uploaded Per Arm

All uploads are isolated under **`zcy12333/CoDe-OPD-StageA-WebShop/webshop_filler_plasticity_3b_s0/`** (`MODELSCOPE_SUBDIR=webshop_filler_plasticity_3b_s${SEED}`) so they never mix with previous Stage A files at the repository root:

```text
zcy12333/CoDe-OPD-StageA-WebShop/
└── webshop_filler_plasticity_3b_s0/
    ├── live/
    │   ├── webshop_3b_grpo_opsd_filler_s0_live_records.tar.gz
    │   └── webshop_3b_arm2_s60_to_grpo_s0_live_records.tar.gz
    ├── bundles/
    │   ├── webshop_3b_grpo_opsd_filler_s0_summary_bundle.tar.gz
    │   └── webshop_3b_arm2_s60_to_grpo_s0_summary_bundle.tar.gz
    └── hf_exports/
        ├── webshop_3b_grpo_opsd_filler_s0_step_{30,60,90,120,150}/
        └── webshop_3b_arm2_s60_to_grpo_s0_step_{30,60,90}/
```

Every arm passes `scripts/verify_deliverables.py`:
1. **Periodic live records & HF checkpoints (`live/` and `hf_exports/`)**:
   - Non-blocking single-threaded background sync every `LIVE_UPLOAD_INTERVAL` seconds (`600s` default, `LIVE_UPLOAD=1`, `LIVE_UPLOAD_CKPTS=1`): uploads `live/webshop_3b_<arm>_s0_live_records.tar.gz` (skipping unchanged snapshots) and serially CPU-merges (`CUDA_VISIBLE_DEVICES=""`) & uploads each completed checkpoint step to `hf_exports/webshop_3b_<arm>_s0_step_<N>/` once `latest_checkpointed_iteration.txt` and all 8 FSDP rank shards are present. Logs to `<arm>/live_upload.log` without interrupting training; already-uploaded steps are skipped at arm completion via the shared `(repo_id, repo_subdir)` marker.
2. **Per-arm final summary bundle (`bundles/webshop_3b_<arm>_s0_summary_bundle.tar.gz`)**:
   - `runs/train-*/metrics.jsonl`, `config.json`, `command.txt`, `provenance.json`, `run.log`
   - `runs/evaluate-*/evaluation/{summary.json,per_pass.json,traces/*.jsonl}` (`500` goals × `4` passes, `T=0.4`)
3. **Merged HF bf16 `safetensors` checkpoints (`hf_exports/`)**:
   - `grpo_opsd_filler`: `webshop_3b_grpo_opsd_filler_s0_step_{30,60,90,120,150}`
   - `arm2_s60_to_grpo`: `webshop_3b_arm2_s60_to_grpo_s0_step_{30,60,90}` (corresponding to total steps `90/120/150`)

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
