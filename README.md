# CoDe-OPD (Stage A): Confidence-Decoupled On-Policy Self-Distillation

Clean, apples-to-apples **Stage A** codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `WebShop`) to test whether per-token one-sided logit projection (`CoDe`) outperforms both plain `Skill-SD` and mini-batch parameter-level `CORD` under identical fixed-skill supervision.

---

## Stage A Experimental Design (WebShop, Fixed Skill Bank)

All 3 arms share the exact same environment (`WebShop`), base model (`Qwen/Qwen2.5-3B-Instruct`), frozen skill bank (`skills/webshop/`), GRPO objective, and sampled-token `Skill-SD` ($k_3$, $\lambda = 0.001$) teacher supervision. The **only** controlled variable is how the distillation gradient is projected:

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
| Training Steps & Checkpoints | `150` steps; validation every `5` steps (`128` fixed goals); checkpoints saved at Step `60`, `120`, `150` (`--save-freq 60`) |
| Final Evaluation | `500` held-out test goals (`manifests/webshop_test.json`), `4`-repeat stochastic eval (`T=0.4`) + Step 60→150 learnability & likelihood-suppression diagnostics |

---

## Method (`CoDe` on Sampled-Token `Skill-SD`)

For each response token $t$ with student logits $z_t$, probability distribution $q_t = \operatorname{softmax}(z_t)$, sampled token $y_t$, and entropy gradient $h_t = \nabla_{z_t} H(q_t) = -q_t(\log q_t + H(q_t))$:

1. **Raw sampled-token logit update direction**: $d_t = c_t (e_{y_t} - q_t)$, where $c_t = -\partial \psi_t / \partial \log q_t(y_t)$.
2. **One-sided non-entropy-crushing projection** (intervenes only when $d_t^\top h_t < 0$):
   $$\tilde{d}_t = d_t - \gamma_t h_t, \qquad \gamma_t = \frac{\min(0, d_t^\top h_t)}{\|h_t\|^2 + \varepsilon} \le 0.$$
3. **Exact memory-free scalar surrogate** (implemented in `verl/trainer/ppo/cord_utils.py`):
   $$\tilde{\psi}_t = -\operatorname{sg}(c_t)\,\log q_t(y_t) + \operatorname{sg}(\gamma_t)\,H(q_t),$$
   which yields the exact projected logit gradient $-\tilde{d}_t$ without retaining any full-vocabulary tensor in the autograd graph, and runs in a **single** actor forward pass per micro-batch (matching `skillsd_base` wall-clock speed).

---

## Quick Start

### 1. Setup WebShop Catalog & Lucene Index
Requires `pyserini` and Java 21 (see `requirements.txt`). Supports `HF_ENDPOINT` for mirror access:
```bash
bash scripts/setup_webshop.sh
export WEBSHOP_DATA="$(pwd)/data/webshop"
export WEBSHOP_INDEX="$(pwd)/data/webshop/indexes"
```

### 2. Autograd Exactness Unit Test
```bash
PYTHONPATH=. python tests/test_code_projection.py
```

### 3. Stage A Full 150-Step Training (WebShop)

**On 8× H200 (141GB NVLink) — Recommended Turnkey Pipeline** (~4–5.5 h for `skillsd_cord` + `skillsd_code`, includes preflight unit test, 150-step training, 500-goal 4-pass eval, deliverables check, and lightweight `.tar.gz` bundle):
```bash
# Default: runs skillsd_cord + skillsd_code end-to-end
bash scripts/run_stage_a_h200.sh

# Or run all 3 arms (skillsd_base + skillsd_cord + skillsd_code, ~5.5-8 h):
ARMS="skillsd_base skillsd_cord skillsd_code" bash scripts/run_stage_a_h200.sh

# Mainland China server with local model & automatic private ModelScope upload:
# HF_ENDPOINT=https://hf-mirror.com MODEL=/path/to/Qwen2.5-3B-Instruct \
#   MODELSCOPE_API_TOKEN="<your-token>" MODELSCOPE_REPO="<user>/CoDe-OPD-StageA-WebShop" \
#   bash scripts/run_stage_a_h200.sh
```

Or launch individual arms manually on 8× H200:
```bash
TP=1 MICRO_BS=8 LOGPROB_MICRO_BS=16 GPU_MEM_UTIL=0.65 bash scripts/run_stage_a.sh skillsd_base
TP=1 MICRO_BS=8 LOGPROB_MICRO_BS=16 GPU_MEM_UTIL=0.65 bash scripts/run_stage_a.sh skillsd_cord
TP=1 MICRO_BS=8 LOGPROB_MICRO_BS=16 GPU_MEM_UTIL=0.65 bash scripts/run_stage_a.sh skillsd_code
```

**On 8× RTX A6000 (48GB PCIe)** (~3.5–5 h per arm):
```bash
NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 TP=1 MICRO_BS=4 LOGPROB_MICRO_BS=8 \
  bash scripts/run_stage_a.sh skillsd_base
NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 TP=1 MICRO_BS=4 LOGPROB_MICRO_BS=8 \
  bash scripts/run_stage_a.sh skillsd_cord
NCCL_IB_DISABLE=1 NCCL_CUMEM_ENABLE=0 TP=1 MICRO_BS=4 LOGPROB_MICRO_BS=8 \
  bash scripts/run_stage_a.sh skillsd_code
```

Every run writes real-time per-step JSON metrics to `<output_dir>/runs/<run_id>/metrics.jsonl` in addition to `run.log`.

### 4. Final Test Evaluation (500 Goals × 4 Passes)
```bash
bash scripts/evaluate.sh --task webshop --method skillsd_code \
  --gpus 8 --tensor-parallel 1 \
  --output-dir outputs/stage_a_webshop_skillsd_code \
  --checkpoint outputs/stage_a_webshop_skillsd_code/checkpoints/global_step_150
```

*(Optional: to run ALFWorld instead of WebShop, set `TASK=alfworld` before `scripts/run_stage_a.sh`.)*

---

## Deliverables & Acceptance Criteria

Every completed arm (`outputs/stage_a_webshop_<method>/`) must deliver:

1. **Per-step training metrics & logs** (`runs/train-*/`):
   - `metrics.jsonl`: all `150` steps, finite values only (no `NaN`/`Inf`), including `val/success_rate` (every 5 steps), `actor/entropy_loss`, `actor/actual_entropy_drift`, `actor/cord_distillation_loss`, `actor/pg_loss`, `actor/kl_loss`, `actor/grad_norm`, `timing_s/step`, plus method-specific fields (`actor/cord_cosine` for `skillsd_cord`; `actor/code_proj_tok_ratio`, `actor/code_removed_energy_ratio`, `actor/code_post_crush_energy_ratio < 1e-4` for `skillsd_code`).
   - `run.log`, `config.json`, `command.txt`, `provenance.json`, and **no** `storage-stop.json`.
2. **Mandatory checkpoints** (`checkpoints/`):
   - `checkpoints/global_step_60/actor/` (all `8` FSDP shards intact — for mid-training learnability & likelihood diagnostics)
   - `checkpoints/global_step_150/actor/` (all `8` FSDP shards intact — final checkpoint)
   - (`global_step_120` optional; keep if disk allows.)
3. **Final 500-goal test evaluation** (`runs/evaluate-*/evaluation/`):
   - `summary.json` (`num_passes: 4`, 500 held-out WebShop goals at `T=0.4`)
   - `per_pass.json` (4 per-pass breakdowns for paired bootstrap significance tests)

Run the built-in verifier after each arm finishes:
```bash
python scripts/verify_deliverables.py outputs/stage_a_webshop_skillsd_cord --method skillsd_cord --gpus 8 --steps 150
python scripts/verify_deliverables.py outputs/stage_a_webshop_skillsd_code --method skillsd_code --gpus 8 --steps 150
```

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
