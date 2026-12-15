# CoDe-OPD (Stage A): Confidence-Decoupled On-Policy Self-Distillation

Clean, apples-to-apples Stage A codebase built on top of [`LvAoAo/CORD-release`](https://github.com/LvAoAo/CORD-release) (`verl` + `vLLM` + `ALFWorld`) to compare three fixed-skill online self-distillation arms under identical `Skill-SD` ($k_3$, $\lambda = 0.001$) supervision:

| Arm (`--method`) | Base Distillation | Projection | Key Logged Metrics |
|---|---|---|---|
| `skillsd_base` | `Skill-SD` ($k_3$, $\lambda=0.001$) | None (`none`) | `actor/cord_distillation_loss`, `actor/actual_entropy_drift` |
| `skillsd_cord` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Mini-batch parameter-level CORD (`cord`) | `actor/cord_cosine`, `actor/cord_projection_applied`, `actor/actual_entropy_drift` |
| `skillsd_code` | `Skill-SD` ($k_3$, $\lambda=0.001$) | Per-token one-sided logit-level CoDe (`code`) | `actor/code_proj_tok_ratio`, `actor/code_removed_energy_ratio`, `actor/code_post_crush_energy_ratio`, `actor/actual_entropy_drift` |

## Method (`CoDe` on Sampled-Token `Skill-SD`)

For each response token $t$ with student logits $z_t$, probability distribution $q_t = \operatorname{softmax}(z_t)$, sampled token $y_t$, and entropy gradient $h_t = \nabla_{z_t} H(q_t) = -q_t(\log q_t + H(q_t))$:

1. Raw sampled-token logit update direction: $d_t = c_t (e_{y_t} - q_t)$ where $c_t = -\partial \psi_t / \partial \log q_t(y_t)$.
2. One-sided non-entropy-crushing projection:
   $$\tilde{d}_t = d_t - \gamma_t h_t, \qquad \gamma_t = \frac{\min(0, d_t^\top h_t)}{\|h_t\|^2 + \varepsilon} \le 0.$$
3. Exact memory-free scalar surrogate (implemented in `verl/trainer/ppo/cord_utils.py`):
   $$\tilde{\psi}_t = -\operatorname{sg}(c_t)\,\log q_t(y_t) + \operatorname{sg}(\gamma_t)\,H(q_t),$$
   which produces exact logit gradient $-\tilde{d}_t$ without retaining any full-vocabulary tensor in the autograd graph, and runs in a single forward pass per micro-batch.

## Quick Verification

### 1. Autograd Exactness Unit Test
```bash
PYTHONPATH=. python tests/test_code_projection.py
```

### 2. 4× RTX 4090 End-to-End ALFWorld Smoke Test (All 3 Arms)
```bash
export ALFWORLD_DATA=/path/to/alfworld
MODEL=/path/to/Qwen2.5-3B-Instruct bash scripts/smoke_test_4090.sh
```

### 3. Stage A Full 150-Step Training (CORD Table 8 Hyperparameters)
```bash
export ALFWORLD_DATA=/path/to/alfworld
bash scripts/run_stage_a.sh skillsd_base
bash scripts/run_stage_a.sh skillsd_cord
bash scripts/run_stage_a.sh skillsd_code
```

Each production run saves checkpoints at Step 60, Step 120, and Step 150 (`--save-freq 60`) for trajectory-level learnability & likelihood-suppression diagnostics.

## Attribution

Based on the official CORD release (`CORD: Conflict-Aware Optimization for Joint RL and Distillation in Agents`, `LvAoAo/CORD-release`) and `verl`.
