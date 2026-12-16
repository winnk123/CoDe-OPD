# CoDe-OPD (Stage A): Confidence-Decoupled On-Policy Self-Distillation

Clean, apples-to-apples **Stage A** codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `WebShop`) to compare fixed-skill online self-distillation methods under identical `Skill-SD` ($k_3$, $\lambda = 0.001$) supervision.

---

## Turnkey Execution Runbook (8× H200 — Copy-Paste for Operator / AI Agent)

Follow **Steps 0 → 3** in order on a Linux 8× H200 (141GB) server. Every step is idempotent and fails fast if anything is missing.

### Step 0: Disk & Repository Setup
Ensure the target partition has **≥ 200 GiB free disk space** (`df -h` — required for 64 GiB safety reserve + 3×13 GiB FSDP checkpoints + ~6 GiB HF exports):
```bash
df -h /data   # pick a partition with >= 200 GiB free
cd /data      # or your workspace root
git clone https://github.com/winnk123/CoDe-OPD.git
cd CoDe-OPD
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

### Step 2: Run Complete 8× H200 Pipeline (Inside `tmux`, ~4–5.5 Hours Total)
`scripts/run_stage_a_h200.sh` automatically runs **all 7 stages** end-to-end:
1. Preflight checks (8 GPUs, ≥ 180 GiB disk, Python/Java/spaCy/ModelScope imports)
2. WebShop 1,000-product catalog download & Lucene index build (if not already present)
3. 2-second GPU autograd unit test (`tests/test_code_projection.py`)
4. 150-step training for `skillsd_cord` and `skillsd_code` (saves Step 60, 120, 150 checkpoints; writes real-time `metrics.jsonl`)
5. Final 500-goal × 4-pass (`T=0.4`) evaluation for each arm + `verify_deliverables.py` acceptance check
6. Lightweight summary archive (`stage_a_h200_webshop_summary_bundle.tar.gz`, < 10 MB) + FSDP→HF bf16 `safetensors` merge for Step 60 & Step 150 (~5.8 GB each)
7. Automatic upload of the summary bundle + 4 merged HF checkpoints to the **private** ModelScope repo (when `MODELSCOPE_API_TOKEN` and `MODELSCOPE_REPO` are set)

```bash
tmux new -s code_opd_h200
cd /data/CoDe-OPD
conda activate cord
export JAVA_HOME="${CONDA_PREFIX}/lib/jvm"

# Optional for Mainland China servers:
export HF_ENDPOINT=https://hf-mirror.com
# Optional if Qwen2.5-3B-Instruct is already downloaded locally:
# export MODEL=/path/to/Qwen2.5-3B-Instruct

# Optional automatic private ModelScope upload (pass token via env var; never commit tokens):
export MODELSCOPE_API_TOKEN="<paste-token-here>"
export MODELSCOPE_REPO="<username>/CoDe-OPD-StageA-WebShop"

# Launch (default ARMS="skillsd_cord skillsd_code"; ~4-5.5 hours total)
bash scripts/run_stage_a_h200.sh

# To run all 3 arms including plain skillsd_base (~5.5-8 hours):
# ARMS="skillsd_base skillsd_cord skillsd_code" bash scripts/run_stage_a_h200.sh
```

### Step 3: Live Monitoring & Recovery
```bash
# Watch live per-step metrics (flushed every step)
tail -f outputs/h200_stage_a_webshop/skillsd_code/runs/train-*/metrics.jsonl

# Watch full training log
tail -f outputs/h200_stage_a_webshop/skillsd_code/runs/train-*/run.log
```
- If `skillsd_cord` succeeded and you only need to rerun `skillsd_code` later:
  `ARMS="skillsd_code" bash scripts/run_stage_a_h200.sh` (remove the incomplete `outputs/h200_stage_a_webshop/skillsd_code/checkpoints` first if retrying the same arm).
- If training + eval succeeded and you only want to retry the ModelScope upload:
  ```bash
  python scripts/export_hf_and_upload.py upload \
    --repo-id "${MODELSCOPE_REPO}" \
    --bundle outputs/h200_stage_a_webshop/stage_a_h200_webshop_summary_bundle.tar.gz \
    --hf-root outputs/h200_stage_a_webshop/hf_checkpoints
  ```

---

## Stage A Experimental Design (WebShop, Fixed Skill Bank)

All arms share the exact same environment (`WebShop`), base model (`Qwen/Qwen2.5-3B-Instruct`), frozen skill bank (`skills/webshop/`), GRPO objective, and sampled-token `Skill-SD` ($k_3$, $\lambda = 0.001$) teacher supervision:

| Arm (`--method`) | Base Distillation | Gradient Projection | Key Logged Metrics (`metrics.jsonl`) |
|---|---|---|---|
| `skillsd_base` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | `actor/cord_distillation_loss`, `actor/actual_entropy_drift` |
| `skillsd_cord` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Mini-batch parameter-level `CORD` (`cord`) | `actor/cord_cosine`, `actor/cord_projection_applied`, `actor/actual_entropy_drift` |
| `skillsd_code` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Per-token one-sided logit-level `CoDe` (`code`) | `actor/code_proj_tok_ratio`, `actor/code_removed_energy_ratio`, `actor/code_post_crush_energy_ratio`, `actor/actual_entropy_drift` |

### Fixed Hyperparameters (CORD Table 8 — WebShop)

| Setting | Value |
|---|---|
| Task / Env | `WebShop` (`use_small=True`, `human_goals=False`, `max_steps=15`, `history_length=2`, `max_prompt_length=4096`) |
| Base Model | `Qwen/Qwen2.5-3B-Instruct` |
| Teacher Supervision | Frozen Fixed Skill Bank (`skills/webshop/`), sampled-token `Skill-SD` ($k_3$, ratio cap `2.0`, $\lambda = 0.001$) |
| RL Algorithm | `GRPO` (`train_batch_size=16`, `rollout_n=8`, `mini_batch=64`, `lr=1e-6`, `kl_loss_coef=0.01`, `low_var_kl`) |
| Training & Checkpoints | `150` steps; validation every `5` steps (`128` fixed goals); checkpoints saved at Step `60`, `120`, `150` (`--save-freq 60`) |
| Final Evaluation | `500` held-out test goals (`manifests/webshop_test.json`), `4`-repeat stochastic eval (`T=0.4`) |

---

## Method (`CoDe` on Sampled-Token `Skill-SD`)

For each response token $t$ with student logits $z_t$, probability distribution $q_t = \operatorname{softmax}(z_t)$, sampled token $y_t$, and entropy gradient $h_t = \nabla_{z_t} H(q_t) = -q_t(\log q_t + H(q_t))$:

1. **Raw sampled-token logit update direction**: $d_t = c_t (e_{y_t} - q_t)$, where $c_t = -\partial \psi_t / \partial \log q_t(y_t)$.
2. **One-sided non-entropy-crushing projection** (intervenes only when $d_t^\top h_t < 0$):
   $$\tilde{d}_t = d_t - \gamma_t h_t, \qquad \gamma_t = \frac{\min(0, d_t^\top h_t)}{\|h_t\|^2 + \varepsilon} \le 0.$$
3. **Exact memory-free scalar surrogate** (`verl/trainer/ppo/cord_utils.py`):
   $$\tilde{\psi}_t = -\operatorname{sg}(c_t)\,\log q_t(y_t) + \operatorname{sg}(\gamma_t)\,H(q_t),$$
   yielding the exact projected logit gradient $-\tilde{d}_t$ in a **single** actor forward pass per micro-batch without retaining any full-vocabulary tensor in the autograd graph.

---

## Deliverables & Acceptance Criteria

Every completed arm (`outputs/h200_stage_a_webshop/<method>/`) must pass `scripts/verify_deliverables.py`:
1. `runs/train-*/metrics.jsonl`: `150` training steps (`step=1..150`), all finite, no `storage-stop.json`; `skillsd_code` has `actor/code_post_crush_energy_ratio < 1e-4`.
2. `runs/evaluate-*/evaluation/summary.json` & `per_pass.json`: `num_passes == 4` on `500` held-out WebShop goals.
3. `stage_a_h200_webshop_summary_bundle.tar.gz` (< 10 MB) + merged HF bf16 weights `hf_checkpoints/webshop_<method>_step_{60,150}/` (~5.8 GB each) uploaded to the private ModelScope repo.

*(Optional: for 8× RTX A6000 48GB, run `NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 TP=1 MICRO_BS=4 LOGPROB_MICRO_BS=8 bash scripts/run_stage_a.sh <method>`; for ALFWorld instead of WebShop, set `TASK=alfworld`.)*

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
