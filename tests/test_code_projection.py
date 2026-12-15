"""Unit tests verifying exactness of the memory-free CoDe scalar surrogate."""

import torch
import torch.nn.functional as F

from verl.trainer.ppo.cord_utils import compute_code_distillation_loss, compute_code_vocab_stats


def test_code_surrogate_exact_gradient_match_fp64():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, V = 4, 12, 512
    eps = 1e-8

    logits = torch.randn(B, T, V, device=device, dtype=torch.float64) * 1.5
    logits[0, 0, 5] += 20.0  # near-one-hot
    logits[0, 1] = 0.0  # exact uniform (h_t == 0)
    logits.requires_grad_(True)

    responses = torch.randint(0, V, (B, T), device=device)
    responses[0, 0] = 5
    responses[0, 2] = logits[0, 2].argmax()
    responses[0, 3] = logits[0, 3].argmin()

    with torch.no_grad():
        lp0 = F.log_softmax(logits, dim=-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
        teacher_lp = lp0 + torch.randn_like(lp0) * 1.2
        teacher_lp[1, 0] = lp0[1, 0] + 25.0  # -ell > 20 clamp
        teacher_lp[1, 1] = lp0[1, 1] - 5.0  # ell > 0
        old_lp = lp0 + torch.randn_like(lp0) * 0.5
        old_lp[2, 0] = lp0[2, 0] - 2.0  # ratio > 2 clamp
        old_lp[2, 1] = lp0[2, 1] - 12.0  # log_ratio > 10 & ratio > 2 clamp

    response_mask = torch.ones(B, T, device=device, dtype=torch.float64)
    response_mask[:, -2:] = 0.0

    # Explicit full-vocab reference projection
    log_q = F.log_softmax(logits, dim=-1)
    q = log_q.exp()
    s = log_q.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    H = -(q * log_q).sum(dim=-1)
    ell = s - teacher_lp
    base = torch.exp((-ell).clamp(max=20.0)) - 1.0 + ell
    ratio = torch.exp((s - old_lp).clamp(max=10.0)).clamp(max=2.0)
    psi = ratio * base
    loss_raw = (psi * response_mask).sum() / response_mask.sum()
    g_raw = torch.autograd.grad(loss_raw, logits, retain_graph=True)[0]
    g_H = torch.autograd.grad(H.sum(), logits, retain_graph=True)[0]
    d = -g_raw
    dot_dh_ref = (d * g_H).sum(dim=-1, keepdim=True)
    h_norm2_ref = (g_H * g_H).sum(dim=-1, keepdim=True)
    gamma_ref = torch.clamp(dot_dh_ref, max=0.0) / (h_norm2_ref + eps)
    g_ref = -(d - gamma_ref * g_H)

    # CoDe scalar surrogate (fp32 stats helper runs in fp32; check both fp32 and fp64)
    z2 = logits.detach().float().clone().requires_grad_(True)
    log_q2 = F.log_softmax(z2, dim=-1)
    s2 = log_q2.gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    pd2 = F.softmax(z2, dim=-1)
    H2 = torch.logsumexp(z2, dim=-1) - (pd2 * z2).sum(dim=-1)
    dot_q_h, h_norm2, q_norm2 = compute_code_vocab_stats(z2.reshape(-1, V), chunk_size=16)

    surrogate_loss, raw_val, code_metrics = compute_code_distillation_loss(
        student_log_probs=s2,
        entropy=H2,
        teacher_log_probs=teacher_lp.float(),
        old_log_probs=old_lp.float(),
        response_mask=response_mask.float(),
        dot_q_h=dot_q_h.view(B, T),
        h_norm2=h_norm2.view(B, T),
        q_norm2=q_norm2.view(B, T),
        recipe="skillsd",
        loss_agg_mode="token-mean",
        eps=eps,
    )
    g_fast = torch.autograd.grad(surrogate_loss, z2)[0]

    rel_diff = (g_ref.float() - g_fast).norm().item() / (g_ref.float().norm().item() + 1e-12)
    assert torch.isfinite(g_fast).all(), "Non-finite CoDe gradient!"
    assert rel_diff < 1e-6, f"Relative gradient diff too large: {rel_diff}"
    assert abs(raw_val - loss_raw.item()) / (abs(loss_raw.item()) + 1e-12) < 1e-5
    assert 0.0 < code_metrics["actor/code_proj_tok_ratio"] < 1.0
    assert code_metrics["actor/code_post_crush_energy_ratio"] < 1e-5
    print(
        f"PASS: rel_diff={rel_diff:.3e}, proj_tok_ratio={code_metrics['actor/code_proj_tok_ratio']:.3f}, "
        f"removed_energy={code_metrics['actor/code_removed_energy_ratio']:.3f}, "
        f"post_crush={code_metrics['actor/code_post_crush_energy_ratio']:.3e}"
    )


if __name__ == "__main__":
    test_code_surrogate_exact_gradient_match_fp64()
