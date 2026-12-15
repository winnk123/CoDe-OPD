"""Fixed distillation recipes, mini-batch CORD projection, and per-token CoDe projection."""

import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import agg_loss


# The coefficient multiplies the auxiliary loss before gradient accumulation.
CORD_RECIPES = {
    "skillsd": {"coefficient": 0.001, "estimator": "k3", "gate_beta": 0.0},
    "sdar": {"coefficient": 0.01, "estimator": "k1", "gate_beta": 5.0},
}

VALID_PROJECTION_MODES = ("none", "cord", "code")


def compute_cord_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    recipe: str,
    loss_agg_mode: str = "token-mean",
) -> torch.Tensor:
    """Compute the selected base method's distillation loss.

    Skill-SD uses an importance-weighted k3 term with an importance-ratio cap
    of 2. SDAR uses the teacher/student log-probability gap with a detached
    confidence gate. Teacher and rollout probabilities are always detached.
    """
    if recipe not in CORD_RECIPES:
        raise ValueError(f"Unknown CORD recipe: {recipe}")
    teacher_log_probs = teacher_log_probs.detach()
    old_log_probs = old_log_probs.detach()
    ell = student_log_probs - teacher_log_probs
    if recipe == "skillsd":
        base = torch.exp((-ell).clamp(max=20.0)) - 1.0 + ell
        ratio = torch.exp((student_log_probs - old_log_probs).clamp(max=10.0)).clamp(max=2.0)
        per_token_loss = ratio * base
    else:
        gate = torch.sigmoid(5.0 * (teacher_log_probs - student_log_probs)).detach()
        per_token_loss = -ell * gate
    return agg_loss(loss_mat=per_token_loss, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)


@torch.no_grad()
def compute_code_vocab_stats(logits_2d: torch.Tensor, chunk_size: int = 256):
    """Compute detached per-token vocab statistics required for exact CoDe projection.

    For each token's student logits z_t with q_t = softmax(z_t) and entropy
    gradient h_t = dH(q_t)/dz_t = -q_t * (log q_t + H(q_t)), returns:
      - dot_q_h: sum_v q_t(v) * h_t(v)
      - h_norm2: sum_v h_t(v)^2
      - q_norm2: sum_v q_t(v)^2
    Computed chunk-by-chunk in fp32 under torch.no_grad() for minimal VRAM.
    """
    n_tokens = logits_2d.shape[0]
    device = logits_2d.device
    dot_q_h = torch.empty(n_tokens, device=device, dtype=torch.float32)
    h_norm2 = torch.empty(n_tokens, device=device, dtype=torch.float32)
    q_norm2 = torch.empty(n_tokens, device=device, dtype=torch.float32)
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        z = logits_2d[start:end].float()
        log_q = F.log_softmax(z, dim=-1)
        q = log_q.exp()
        entropy = -(q * log_q).sum(dim=-1, keepdim=True)
        h = -q * (log_q + entropy)
        dot_q_h[start:end] = (q * h).sum(dim=-1)
        h_norm2[start:end] = (h * h).sum(dim=-1)
        q_norm2[start:end] = (q * q).sum(dim=-1)
    return dot_q_h, h_norm2, q_norm2


def compute_code_distillation_loss(
    student_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    dot_q_h: torch.Tensor,
    h_norm2: torch.Tensor,
    q_norm2: torch.Tensor,
    recipe: str = "skillsd",
    loss_agg_mode: str = "token-mean",
    eps: float = 1e-8,
):
    """Exact one-sided Confidence-Decoupled (CoDe) surrogate distillation loss.

    For sampled-token distillation loss psi_t(s_t) where s_t = log q_t(y_t),
    the raw logit update direction is d_t = c_t * (e_{y_t} - q_t) with
    c_t = -d(psi_t)/d(s_t). CoDe projects out only the entropy-crushing
    component along h_t = dH(q_t)/dz_t when d_t^T h_t < 0:

        d_tilde_t = d_t - gamma_t * h_t,
        gamma_t   = min(0, d_t^T h_t) / (||h_t||^2 + eps) <= 0.

    The scalar surrogate loss:

        psi_tilde_t = -sg(c_t) * s_t + sg(gamma_t) * H(q_t)

    has exact gradient -d_tilde_t with respect to student logits z_t without
    retaining any vocab-sized tensor in the autograd graph.
    """
    if recipe not in CORD_RECIPES:
        raise ValueError(f"Unknown CORD recipe: {recipe}")

    with torch.no_grad():
        s_det = student_log_probs.detach().float()
        h_det = entropy.detach().float()
        t_det = teacher_log_probs.detach().float()
        o_det = old_log_probs.detach().float()
        mask_f = response_mask.float()
        mask_bool = mask_f > 0.0

        ell = s_det - t_det
        if recipe == "skillsd":
            neg_ell = -ell
            exp_neg_ell = torch.exp(neg_ell.clamp(max=20.0))
            base = exp_neg_ell - 1.0 + ell
            dbase_ds = 1.0 - torch.where(neg_ell <= 20.0, exp_neg_ell, torch.zeros_like(exp_neg_ell))
            log_ratio = s_det - o_det
            raw_ratio = torch.exp(log_ratio.clamp(max=10.0))
            ratio = raw_ratio.clamp(max=2.0)
            dratio_ds = torch.where(raw_ratio < 2.0, raw_ratio, torch.zeros_like(raw_ratio))
            raw_per_token_loss = ratio * base
            c_t = -(dratio_ds * base + ratio * dbase_ds)
        else:
            gate = torch.sigmoid(5.0 * (t_det - s_det))
            raw_per_token_loss = -ell * gate
            c_t = gate

        raw_distill_loss = agg_loss(
            loss_mat=raw_per_token_loss, loss_mask=mask_f, loss_agg_mode=loss_agg_mode
        ).item()

        q_y = torch.exp(s_det)
        h_y = -q_y * (s_det + h_det)
        dot_dh = c_t * (h_y - dot_q_h.float())
        h_norm2_f = h_norm2.float()
        gamma_t = torch.clamp(dot_dh, max=0.0) / (h_norm2_f + eps)

        # Diagnostic energy statistics over valid response tokens.
        d_norm2 = (c_t * c_t) * (1.0 - 2.0 * q_y + q_norm2.float()).clamp_min(0.0)
        removed_energy = (gamma_t * gamma_t) * h_norm2_f
        neg_dot = torch.clamp(dot_dh, max=0.0)
        raw_crush_energy = (neg_dot * neg_dot) / (h_norm2_f + eps)
        post_dot = dot_dh - gamma_t * h_norm2_f
        post_neg_dot = torch.clamp(post_dot, max=0.0)
        post_crush_energy = (post_neg_dot * post_neg_dot) / (h_norm2_f + eps)

        valid_tokens = mask_f.sum().clamp_min(1.0)
        total_d_energy = (d_norm2 * mask_f).sum().clamp_min(1e-12)
        proj_tok_ratio = ((dot_dh < 0.0) & mask_bool).float().sum() / valid_tokens
        removed_energy_ratio = (removed_energy * mask_f).sum() / total_d_energy
        raw_crush_energy_ratio = (raw_crush_energy * mask_f).sum() / total_d_energy
        post_crush_energy_ratio = (post_crush_energy * mask_f).sum() / total_d_energy
        mean_entropy = (h_det * mask_f).sum() / valid_tokens

    surrogate_per_token = -c_t.to(student_log_probs.dtype) * student_log_probs + gamma_t.to(entropy.dtype) * entropy
    surrogate_loss = agg_loss(loss_mat=surrogate_per_token, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

    code_metrics = {
        "actor/code_proj_tok_ratio": proj_tok_ratio.item(),
        "actor/code_removed_energy_ratio": removed_energy_ratio.item(),
        "actor/code_raw_crush_energy_ratio": raw_crush_energy_ratio.item(),
        "actor/code_post_crush_energy_ratio": post_crush_energy_ratio.item(),
        "actor/code_mean_entropy": mean_entropy.item(),
    }
    return surrogate_loss, raw_distill_loss, code_metrics


def combine_cord_gradients(parameters, main_grads, auxiliary_grads):
    """Combine accumulated gradient shards, protecting the first objective.

    The auxiliary gradients already include the fixed loss coefficient.
    For a negative global inner product, remove their component along the
    first objective: g = g_main + g_aux - <g_main,g_aux>/||g_main||² g_main.
    Otherwise use their sum. Statistics are reduced across FSDP shards once;
    clipping and the optimizer step happen after this function returns.
    """
    if not (len(parameters) == len(main_grads) == len(auxiliary_grads)):
        raise ValueError("Parameter and gradient lists must have matching lengths")
    metrics = {"actor/cord_projection_applied": 0.0, "actor/cord_cosine": 0.0}
    grad = next((g for grads in (main_grads, auxiliary_grads) for g in grads if g is not None), None)
    if grad is None:
        for parameter in parameters:
            parameter.grad = None
        return metrics

    main_sq = torch.zeros((), device=grad.device, dtype=torch.float32)
    aux_sq = torch.zeros_like(main_sq)
    dot = torch.zeros_like(main_sq)
    for main, auxiliary in zip(main_grads, auxiliary_grads):
        main = main.detach().float() if main is not None else None
        auxiliary = auxiliary.detach().float() if auxiliary is not None else None
        if main is not None:
            main_sq = main_sq + torch.sum(main * main)
        if auxiliary is not None:
            aux_sq = aux_sq + torch.sum(auxiliary * auxiliary)
        if main is not None and auxiliary is not None:
            dot = dot + torch.sum(main * auxiliary)
    totals = torch.stack([main_sq, aux_sq, dot])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
    main_sq, aux_sq, dot = totals.unbind()
    eps = 1e-12
    applied = main_sq.item() > eps and dot.item() < 0.0
    coefficient = dot / (main_sq + eps) if applied else torch.zeros_like(dot)
    for parameter, main, auxiliary in zip(parameters, main_grads, auxiliary_grads):
        combined = main.clone() if main is not None else None
        if auxiliary is not None:
            projected = auxiliary
            if applied and main is not None:
                projected = auxiliary - coefficient.to(device=auxiliary.device, dtype=auxiliary.dtype) * main
            combined = projected.clone() if combined is None else combined + projected
        parameter.grad = combined
    cosine = dot / (main_sq.clamp_min(0).sqrt() * aux_sq.clamp_min(0).sqrt() + eps)
    metrics["actor/cord_projection_applied"] = float(applied)
    metrics["actor/cord_cosine"] = cosine.item()
    return metrics
