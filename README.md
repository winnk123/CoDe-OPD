# CoDe-OPD (Stage A): Confidence-Decoupled On-Policy Self-Distillation

Clean, apples-to-apples **Stage A** codebase built on [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `ALFWorld`) to test whether per-token one-sided logit projection (`CoDe`) outperforms both plain `Skill-SD` and mini-batch parameter-level `CORD` under identical fixed-skill supervision.

---

## Stage A Experimental Design (ALFWorld, Fixed Skill Bank)

All 3 arms share the exact same environment (`ALFWorld`), base model (`Qwen/Qwen2.5-3B-Instruct`), frozen skill bank (`skills/alfworld/`), GRPO objective, and sampled-token `Skill-SD` ($k_3$, $\lambda = 0.001$) teacher supervision. The **only** controlled variable is how the distillation gradient is projected:

| Arm (`--method`) | Base Distillation | Gradient Projection | Key Logged Metrics |
|---|---|---|---|
| `skillsd_base` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | `actor/cord_distillation_loss`, `actor/actual_entropy_drift` |
| `skillsd_cord` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Mini-batch parameter-level `CORD` (`cord`) | `actor/cord_cosine`, `actor/cord_projection_applied`, `actor/actual_entropy_drift` |
| `skillsd_code` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Per-token one-sided logit-level `CoDe` (`code`) | `actor/code_proj_tok_ratio`, `actor/code_removed_energy_ratio`, `actor/code_post_crush_energy_ratio`, `actor/actual_entropy_drift` |

### Fixed Hyperparameters (CORD Table 8)

| Setting | Value |
|---|---|
| Task / Env | `ALFWorld` (`alfworld/AlfredTWEnv`, `max_steps=50`, `history_length=2`) |
| Base Model | `Qwen/Qwen2.5-3B-Instruct` |
| Teacher Supervision | Frozen Fixed Skill Bank (`skills/alfworld/`), sampled-token `Skill-SD` ($k_3$, ratio cap `2.0`, $\lambda = 0.001$) |
| RL Algorithm | `GRPO` (`train_batch_size=16`, `rollout_n=8`, `mini_batch=256`, `lr=1e-6`, `kl_loss_coef=0.01`, `low_var_kl`) |
| Training Steps & Checkpoints | `150` steps; validation every `5` steps (`128` fixed games); checkpoints saved at Step `60`, `120`, `150` (`--save-freq 60`) |
| Evaluation | Greedy validation (`128` games) during training + final `4`-repeat stochastic eval (`T=0.4`) + Step 60→150 learnability & likelihood-suppression diagnostics |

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

## Usage

### 1. Autograd Exactness Unit Test
```bash
PYTHONPATH=. python tests/test_code_projection.py
```

### 2. 4× RTX 4090 End-to-End ALFWorld Smoke Test (All 3 Arms, 2 Steps Each)
```bash
export ALFWORLD_DATA=/path/to/alfworld
MODEL=/path/to/Qwen2.5-3B-Instruct bash scripts/smoke_test_4090.sh
```

### 3. Stage A Full 150-Step Training (8× H200 / A100)
```bash
export ALFWORLD_DATA=/path/to/alfworld
bash scripts/run_stage_a.sh skillsd_base
bash scripts/run_stage_a.sh skillsd_cord
bash scripts/run_stage_a.sh skillsd_code
```

For faster throughput on 8×H200 (141GB) without changing optimization behavior:
```bash
TP=1 MICRO_BS=8 LOGPROB_MICRO_BS=16 bash scripts/run_stage_a.sh skillsd_code
```

---

## Attribution

Built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (*CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents*) and `verl`.
