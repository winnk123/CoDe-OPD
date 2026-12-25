#!/usr/bin/env python3
"""Unit tests for Conditional OPSD (Cov-OPSD, 'Distill the Difference') and Pure OPSD.

Covers:
  1. Deterministic decision-position mask extraction (`build_decision_mask`) across
     WebShop (group 1 action_head + group 2 click_target), ALFWorld (group 1), and
     Search-QA (group 1), including BPE tokenization variants, `<think>` exclusion,
     and strict `response_mask > 0` intersection.
  2. Fixed-shape packing (`pack_decision_positions`, `pack_teacher_dec_logits`) and
     `DataProto` chunking / padding / micro-batching compatibility.
  3. Exact pairwise covariance identity in `fixed` mode (`alpha=0`):
       grad_theta L_cond == (tau / (2 N^2)) sum_{i,j} (J_i - J_j)^T (delta_i - delta_j)
     verified via PyTorch autograd in float64 to < 1e-10 (both dense and compact/full-vocab!).
  4. Stop-gradient (`sg(delta_tilde)`) verification & `tau` scaling verification.
  5. Scheme B (`mode="adaptive"`) RL-gating behavior:
       - aligned (`cos > 0` -> `alpha_k == cos > 0`),
       - opposed (`cos < 0` -> `alpha_k == 0.0`),
       - zero-variance / clipped RL fallback (`||r_k|| < rl_eps` -> `alpha_k == 0.0`),
       - `partial` mode (`alpha_k == 1 - partial_beta`),
       - `fixed` mode (`alpha_k == 0.0`),
       - multi-group independence (group 1 aligned while group 2 opposed).
  6. Edge case: 0-decision-token batch (zero NaN/Inf, attached zero loss, finite backward).
  7. End-to-end `DataParallelPPOActor` tests (both `use_remove_padding=False` and simulated
     `rmpad` index alignment, `compute_log_prob(..., return_dec_logits=True)`, `update_policy`
     for `cov_opsd` adaptive/partial/fixed, `pure_opsd` with `pg_loss_coef=0.0`, and
     `pure_cov_opsd` with `pg_loss_coef=0.0`).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _import_modules():
    """Import real verl modules cleanly even when optional runtime deps (ray/tensordict) are absent."""
    try:
        from verl.trainer.ppo import cord_utils
        from verl.workers.actor import dp_actor
        from verl import DataProto

        return cord_utils, dp_actor, DataProto
    except ModuleNotFoundError:
        if "tensordict" not in sys.modules:
            td_stub = types.ModuleType("tensordict")

            class _MiniTensorDict(dict):
                def __init__(self, d=None, batch_size=None):
                    super().__init__(d or {})
                    if batch_size is None and dict.__len__(self) > 0:
                        first = next(iter(self.values()))
                        batch_size = [first.shape[0]]
                    self.batch_size = list(batch_size or [0])

                def split(self, split_size, dim=0):
                    n = self.batch_size[0]
                    chunks = []
                    for start in range(0, n, split_size):
                        end = min(start + split_size, n)
                        chunks.append(_MiniTensorDict({k: v[start:end] for k, v in self.items()}, [end - start]))
                    return chunks

                def to(self, device):
                    return _MiniTensorDict({k: v.to(device) for k, v in self.items()}, self.batch_size)

                def __len__(self):
                    return self.batch_size[0]

            td_stub.TensorDict = _MiniTensorDict
            sys.modules["tensordict"] = td_stub

        if "ray" not in sys.modules:
            sys.modules["ray"] = types.ModuleType("ray")
        if "codetiming" not in sys.modules:
            ct_stub = types.ModuleType("codetiming")
            ct_stub.Timer = object
            sys.modules["codetiming"] = ct_stub
        if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
            tr_stub = types.ModuleType("transformers")
            tr_stub.PreTrainedTokenizer = object
            sys.modules["transformers"] = tr_stub

        class _MiniDataProto:
            def __init__(self, batch, non_tensor_batch=None, meta_info=None):
                self.batch = batch
                self.non_tensor_batch = non_tensor_batch or {}
                self.meta_info = meta_info or {}

            @classmethod
            def from_dict(cls, tensors, non_tensors=None, meta_info=None):
                td_cls = sys.modules["tensordict"].TensorDict
                return cls(td_cls(dict(tensors)), non_tensors or {}, meta_info or {})

            def select(self, batch_keys=None, non_tensor_batch_keys=None):
                td_cls = sys.modules["tensordict"].TensorDict
                sub_b = td_cls({k: self.batch[k] for k in (batch_keys or self.batch.keys())})
                sub_nt = {k: self.non_tensor_batch[k] for k in (non_tensor_batch_keys or []) if k in self.non_tensor_batch}
                return _MiniDataProto(sub_b, sub_nt, dict(self.meta_info))

            def chunk(self, chunks):
                n = self.batch.batch_size[0]
                assert n % chunks == 0
                step = n // chunks
                td_cls = sys.modules["tensordict"].TensorDict
                out = []
                for i in range(chunks):
                    s, e = i * step, (i + 1) * step
                    out.append(
                        _MiniDataProto(
                            td_cls({k: v[s:e] for k, v in self.batch.items()}, [step]),
                            {k: v[s:e] for k, v in self.non_tensor_batch.items()},
                            dict(self.meta_info),
                        )
                    )
                return out

        pkg_dirs = {
            "verl": str(ROOT / "verl"),
            "verl.utils": str(ROOT / "verl" / "utils"),
            "verl.utils.debug": str(ROOT / "verl" / "utils" / "debug"),
            "verl.trainer": str(ROOT / "verl" / "trainer"),
            "verl.trainer.ppo": str(ROOT / "verl" / "trainer" / "ppo"),
            "verl.workers": str(ROOT / "verl" / "workers"),
            "verl.workers.actor": str(ROOT / "verl" / "workers" / "actor"),
        }
        for name, path in pkg_dirs.items():
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = [path]
                if name == "verl":
                    pkg.DataProto = _MiniDataProto
                if name == "verl.utils.debug":
                    pkg.GPUMemoryLogger = lambda *a, **kw: (lambda fn: fn)
                sys.modules[name] = pkg

        def _load(mod_name: str, rel_path: str):
            if mod_name in sys.modules:
                return sys.modules[mod_name]
            spec = importlib.util.spec_from_file_location(mod_name, os.path.join(str(ROOT), rel_path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod

        _load("verl.utils.device", os.path.join("verl", "utils", "device.py"))
        _load("verl.utils.py_functional", os.path.join("verl", "utils", "py_functional.py"))
        _load("verl.utils.seqlen_balancing", os.path.join("verl", "utils", "seqlen_balancing.py"))
        _load("verl.utils.torch_functional", os.path.join("verl", "utils", "torch_functional.py"))
        # Stub fsdp_utils and ulysses if torch distributed/fsdp2 imports are missing
        if "verl.utils.fsdp_utils" not in sys.modules:
            fu = types.ModuleType("verl.utils.fsdp_utils")
            fu.FSDPModule = type("FSDPModule", (), {})
            fu.fsdp2_clip_grad_norm_ = lambda params, max_norm: torch.nn.utils.clip_grad_norm_(params, max_norm)
            sys.modules["verl.utils.fsdp_utils"] = fu
        if "verl.utils.ulysses" not in sys.modules:
            ul = types.ModuleType("verl.utils.ulysses")
            ul.gather_outpus_and_unpad = lambda x, **kw: x
            ul.ulysses_pad_and_slice_inputs = lambda x, **kw: (x, None, 0)
            ul.ulysses_pad = lambda x, **kw: (x, None, 0)
            sys.modules["verl.utils.ulysses"] = ul

        _load("verl.trainer.ppo.core_algos", os.path.join("verl", "trainer", "ppo", "core_algos.py"))
        cord_utils_mod = _load("verl.trainer.ppo.cord_utils", os.path.join("verl", "trainer", "ppo", "cord_utils.py"))
        base_actor = _load("verl.workers.actor.base", os.path.join("verl", "workers", "actor", "base.py"))
        sys.modules["verl.workers.actor"].BasePPOActor = base_actor.BasePPOActor
        dp_actor_mod = _load("verl.workers.actor.dp_actor", os.path.join("verl", "workers", "actor", "dp_actor.py"))
        return cord_utils_mod, dp_actor_mod, sys.modules["verl"].DataProto


cord_utils, dp_actor_mod, DataProtoCls = _import_modules()


class MockBPETokenizer:
    """Deterministic toy tokenizer supporting arbitrary BPE token chunks (including merged markers)."""

    def __init__(self, vocab: list[str]):
        self.id_to_str = {i: s for i, s in enumerate(vocab)}
        self.str_to_id = {s: i for i, s in enumerate(vocab)}
        self.pad_token_id = 0

    def encode_pieces(self, pieces: list[str]) -> list[int]:
        return [self.str_to_id[p] for p in pieces]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.str_to_id:
            return [self.str_to_id[text]]
        stripped = text.strip()
        if stripped in self.str_to_id:
            return [self.str_to_id[stripped]]
        return []

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_str.get(int(i), "") for i in ids)


class _DictConfig(dict):
    """Minimal OmegaConf-like config supporting both attribute and .get() access."""

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


class TinyCausalLM(nn.Module):
    """Minimal causal LM returning `.logits` of shape (B, S, V) with trainable parameters."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kwargs):
        h = torch.tanh(self.proj(self.embed(input_ids)))
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


# ---------------------------------------------------------------------------
# 1. Decision-position mask extraction tests
# ---------------------------------------------------------------------------


def test_1_build_decision_mask_webshop_alfworld_search_and_bpe_variants():
    vocab = [
        "<pad>",
        "<think>",
        " I should ",
        "click",
        "[",
        "back",
        "]",
        "</think>",
        "<action>",
        "search",
        "red shoes",
        "</action>",
        "click[",
        "buy",
        " now",
        "\n",
        "<",
        "answer",
        ">",
        "\n<",
        "<search",
        "go",
        " to desk 1",
        "take",
        " apple",
        " ",
        "</",
        "think",
        ">\n<",
    ]
    tok = MockBPETokenizer(vocab)

    # WebShop: <think> mentions click[back] (must be ignored!), then <action>click[buy now]</action>
    row_ws_click = tok.encode_pieces(
        ["<think>", " I should ", "click", "[", "back", "]", "</think>", "<action>", "click", "[", "buy", " now", "]", "</action>"]
    )
    # WebShop variant 2: merged "click[" token and leading whitespace after <action>
    row_ws_merged = tok.encode_pieces(
        ["<action>", "\n", "click[", "back", "]", "</action>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>"]
    )
    # WebShop variant 3: search action (only group 1, no group 2)
    row_ws_search = tok.encode_pieces(
        ["<action>", "search", "[", "red shoes", "]", "</action>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>", "<pad>"]
    )
    ws_resp = torch.tensor([row_ws_click, row_ws_merged, row_ws_search], dtype=torch.long)
    ws_mask = torch.ones_like(ws_resp)
    ws_mask[1, 6:] = 0
    ws_mask[2, 6:] = 0

    dec_ws = cord_utils.build_decision_mask(ws_resp, ws_mask, tok, task_type="webshop")
    assert dec_ws.shape == ws_resp.shape
    # Row 0: index 8 is "click" (group 1), index 10 is "buy" (group 2); click[back] in <think> is 0!
    assert dec_ws[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0]
    # Row 1: index 2 is "click[" (group 1), index 3 is "back" (group 2)
    assert dec_ws[1].tolist() == [0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # Row 2: index 1 is "search" (group 1)
    assert dec_ws[2].tolist() == [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    # Strict response_mask intersection: masking out position 10 must zero out group 2!
    ws_mask_zeroed = ws_mask.clone()
    ws_mask_zeroed[0, 10] = 0
    dec_ws_masked = cord_utils.build_decision_mask(ws_resp, ws_mask_zeroed, tok, task_type="webshop")
    assert dec_ws_masked[0, 10].item() == 0
    assert (dec_ws_masked[ws_mask_zeroed == 0] == 0).all()

    # ALFWorld: group 1 right after <action>
    row_alf_1 = tok.encode_pieces(["<think>", " I should ", "</think>", "<action>", "go", " to desk 1", "</action>"])
    row_alf_2 = tok.encode_pieces(["<action>", " ", "take", " apple", "</action>", "<pad>", "<pad>"])
    alf_resp = torch.tensor([row_alf_1, row_alf_2], dtype=torch.long)
    alf_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
    dec_alf = cord_utils.build_decision_mask(alf_resp, alf_mask, tok, task_type="alfworld")
    assert dec_alf[0].tolist() == [0, 0, 0, 0, 1, 0, 0]
    assert dec_alf[1].tolist() == [0, 0, 1, 0, 0, 0, 0]

    # Search-QA: test 4 BPE tokenization variants of </think>\n<search / </think>\n<answer
    s1 = tok.encode_pieces(["</think>", "\n", "<", "search", ">", "<pad>"])
    s2 = tok.encode_pieces(["</think>", "\n<", "answer", ">", "<pad>", "<pad>"])
    s3 = tok.encode_pieces(["</think>", "\n", "<search", ">", "<pad>", "<pad>"])
    s4 = tok.encode_pieces(["</", "think", ">\n<", "answer", ">", "<pad>"])
    s_resp = torch.tensor([s1, s2, s3, s4], dtype=torch.long)
    s_mask = (s_resp != 0).long()
    dec_s = cord_utils.build_decision_mask(s_resp, s_mask, tok, task_type="search")
    assert dec_s[0].tolist() == [0, 0, 0, 1, 0, 0]
    assert dec_s[1].tolist() == [0, 0, 1, 0, 0, 0]
    assert dec_s[2].tolist() == [0, 0, 1, 0, 0, 0]
    assert dec_s[3].tolist() == [0, 0, 0, 1, 0, 0]


# ---------------------------------------------------------------------------
# 2. Packing & DataProto chunking compatibility
# ---------------------------------------------------------------------------


def test_2_pack_and_dataproto_chunking_compatibility():
    torch.manual_seed(0)
    bsz, seq_len, vocab_size, max_dec, top_k = 8, 20, 128, 4, 16
    dec_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
    dec_mask[0, 3] = 1
    dec_mask[0, 7] = 2
    dec_mask[2, 5] = 1
    dec_mask[5, 11] = 1
    dec_mask[5, 14] = 2

    dec_pos, dec_gid, dec_valid = cord_utils.pack_decision_positions(dec_mask, max_dec_per_traj=max_dec)
    assert dec_pos.shape == (bsz, max_dec)
    assert dec_gid.shape == (bsz, max_dec)
    assert dec_valid.shape == (bsz, max_dec)
    assert dec_valid.sum().item() == 5

    responses = torch.randint(0, vocab_size, (bsz, seq_len))
    n_valid = int(dec_valid.sum().item())
    raw_teacher_logits = torch.randn(n_valid, vocab_size)
    action_heads = [1, 5, 9, 13]

    t_ids, t_logits = cord_utils.pack_teacher_dec_logits(
        dec_logits=raw_teacher_logits,
        responses=responses,
        dec_positions=dec_pos,
        dec_valid_mask=dec_valid,
        action_head_ids=action_heads,
        top_k=top_k,
    )
    assert t_ids.shape == (bsz, max_dec, top_k)
    assert t_logits.shape == (bsz, max_dec, top_k)

    # Verify uniqueness, sampled token inclusion, action-head inclusion, and exact logit values
    b_idx, m_idx = torch.nonzero(dec_valid, as_tuple=True)
    for row_i, (b, m) in enumerate(zip(b_idx.tolist(), m_idx.tolist())):
        ids_row = t_ids[b, m].tolist()
        assert len(set(ids_row)) == top_k, "teacher_dec_ids must have strictly unique token IDs"
        sampled_tok = int(responses[b, dec_pos[b, m]].item())
        assert sampled_tok in ids_row, "sampled response token must be guaranteed in support"
        for ah in action_heads:
            assert ah in ids_row, f"action_head {ah} must be guaranteed in support"
        expected_logits = raw_teacher_logits[row_i, t_ids[b, m]]
        assert torch.allclose(t_logits[b, m], expected_logits, atol=1e-6)

    # Verify DataProto chunking across 4 micro-batches preserves leading dim B
    dp = DataProtoCls.from_dict(
        tensors={
            "responses": responses,
            "dec_positions": dec_pos,
            "dec_group_ids": dec_gid,
            "dec_valid_mask": dec_valid,
            "teacher_dec_ids": t_ids,
            "teacher_dec_logits": t_logits,
        }
    )
    chunks = dp.chunk(4)
    assert len(chunks) == 4
    for ch in chunks:
        assert ch.batch["dec_positions"].shape == (2, max_dec)
        assert ch.batch["teacher_dec_ids"].shape == (2, max_dec, top_k)
        assert ch.batch["teacher_dec_logits"].shape == (2, max_dec, top_k)
    reconstructed = torch.cat([c.batch["teacher_dec_logits"] for c in chunks], dim=0)
    assert torch.equal(reconstructed, t_logits)


# ---------------------------------------------------------------------------
# 3. Exact pairwise covariance identity & stop-gradient & tau scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_sparse_compact", [False, True])
def test_3_exact_pairwise_covariance_identity_and_tau_scaling(use_sparse_compact):
    """Verify g_cov == (tau / (2 N^2)) sum_{i,j} (J_i - J_j)^T (delta_i - delta_j) to < 1e-10."""
    torch.manual_seed(42)
    n_samples, hidden_dim, vocab_size, tau = 5, 6, 12, 2.5
    top_k = 7 if use_sparse_compact else vocab_size

    # Linear map z_S(theta) = X @ W^T so exact Jacobians J_i are easy to inspect via autograd
    theta = nn.Parameter(torch.randn(vocab_size, hidden_dim, dtype=torch.float64))
    x_feats = torch.randn(n_samples, hidden_dim, dtype=torch.float64)
    z_s_full = x_feats @ theta.T  # (N, V)
    z_t_full = torch.randn(n_samples, vocab_size, dtype=torch.float64)

    dec_pos = torch.zeros((n_samples, 1), dtype=torch.long)
    dec_gid = torch.ones((n_samples, 1), dtype=torch.long)
    dec_valid = torch.ones((n_samples, 1), dtype=torch.bool)
    responses = torch.randint(0, vocab_size, (n_samples, 1))
    advantages = torch.zeros((n_samples, 1), dtype=torch.float64)
    old_lp = torch.zeros((n_samples, 1), dtype=torch.float64)
    stu_lp = torch.zeros((n_samples, 1), dtype=torch.float64)

    if use_sparse_compact:
        t_ids, t_logits = cord_utils.pack_teacher_dec_logits(
            dec_logits=z_t_full,
            responses=responses,
            dec_positions=dec_pos,
            dec_valid_mask=dec_valid,
            action_head_ids=[0, 1],
            top_k=top_k,
        )
        t_logits = t_logits.double()
        student_input = z_s_full  # flat (N_valid, V) full-vocab path used by dp_actor!
    else:
        t_ids = None
        t_logits = z_t_full.unsqueeze(1)
        student_input = z_s_full.unsqueeze(1)

    loss, metrics = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=student_input,
        teacher_dec_logits=t_logits,
        dec_group_ids=dec_gid,
        dec_valid_mask=dec_valid,
        advantages=advantages,
        old_log_probs=old_lp,
        student_log_probs=stu_lp,
        responses=responses,
        dec_positions=dec_pos,
        teacher_dec_ids=t_ids,
        tau=tau,
        mode="fixed",
        vocab_size=vocab_size,
    )
    loss.backward()
    g_autograd = theta.grad.detach().clone()

    # Independently compute exact pairwise formula:
    #   g_pair = (tau / (2 * N^2)) * sum_{i,j} (J_i - J_j)^T (delta_i - delta_j)
    # where delta_i in R^V is supported on S_i (or full V) and J_i^T v = outer(v, x_i).
    deltas = []
    with torch.no_grad():
        for i in range(n_samples):
            d_full = torch.zeros(vocab_size, dtype=torch.float64)
            if use_sparse_compact:
                ids_i = t_ids[i, 0]
                p_s = F.softmax(z_s_full[i, ids_i] / tau, dim=-1)
                p_t = F.softmax(t_logits[i, 0] / tau, dim=-1)
                d_full[ids_i] = p_s - p_t
            else:
                p_s = F.softmax(z_s_full[i] / tau, dim=-1)
                p_t = F.softmax(z_t_full[i] / tau, dim=-1)
                d_full = p_s - p_t
            deltas.append(d_full)

    g_pair = torch.zeros_like(theta)
    for i in range(n_samples):
        for j in range(n_samples):
            diff_d = deltas[i] - deltas[j]  # (V,)
            diff_x = x_feats[i] - x_feats[j]  # (H,)
            # (J_i - J_j)^T (delta_i - delta_j) = outer(diff_d, diff_x)
            g_pair += torch.outer(diff_d, diff_x)
    g_pair = g_pair * (tau / (2.0 * n_samples * n_samples))

    max_err = (g_autograd - g_pair).abs().max().item()
    assert max_err < 1e-10, f"Pairwise identity mismatch: max_err={max_err}"
    assert metrics["actor/cov_opsd_alpha"] == 0.0
    assert metrics["actor/cov_opsd_dec_count"] == float(n_samples)
    assert 0.0 <= metrics["actor/cov_opsd_shared_energy_ratio"] <= 1.0 + 1e-9

    # Verify stop-gradient: dL/dz_S must equal (tau / N) * delta_tilde EXACTLY (no d(delta)/dz_S leakage!)
    z_s_leaf = z_s_full.detach().clone().requires_grad_(True)
    loss2, _ = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_leaf if use_sparse_compact else z_s_leaf.unsqueeze(1),
        teacher_dec_logits=t_logits,
        dec_group_ids=dec_gid,
        dec_valid_mask=dec_valid,
        advantages=advantages,
        old_log_probs=old_lp,
        student_log_probs=stu_lp,
        responses=responses,
        dec_positions=dec_pos,
        teacher_dec_ids=t_ids,
        tau=tau,
        mode="fixed",
        vocab_size=vocab_size,
    )
    loss2.backward()
    delta_mat = torch.stack(deltas, dim=0)  # (N, V)
    delta_bar = delta_mat.mean(dim=0, keepdim=True)
    expected_dz = (delta_mat - delta_bar) * (tau / n_samples)
    assert torch.allclose(z_s_leaf.grad, expected_dz, atol=1e-10)
    # Sum of gradients across samples in fixed mode MUST be identically zero!
    assert z_s_leaf.grad.sum(dim=0).abs().max().item() < 1e-10


# ---------------------------------------------------------------------------
# 4. Scheme B RL-Gating (aligned / opposed / zero-variance / clipped / partial / multi-group)
# ---------------------------------------------------------------------------


def test_4_scheme_b_rl_gating_all_regimes_and_multigroup():
    vocab_size, tau = 4, 2.5
    # Two decision groups in one batch:
    #   Group 1 (rows 0, 1): teacher strongly favors action 0; student is uniform -> delta_bar_1[0] < 0.
    #     RL gives positive advantage to action 0 -> r_1[0] < 0 -> ALIGNED (cos > 0)!
    #   Group 2 (rows 2, 3): teacher strongly favors action 0; student is uniform -> delta_bar_2[0] < 0.
    #     RL gives NEGATIVE advantage to action 0 -> r_2[0] > 0 -> OPPOSED (cos < 0)!
    z_s = torch.zeros((4, 1, vocab_size), dtype=torch.float64, requires_grad=True)
    z_t = torch.tensor(
        [
            [[4.0, 0.0, 0.0, 0.0]],
            [[3.0, 0.5, 0.0, 0.0]],
            [[4.0, 0.0, 0.0, 0.0]],
            [[3.0, 0.5, 0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    dec_gid = torch.tensor([[1], [1], [2], [2]], dtype=torch.long)
    dec_valid = torch.ones((4, 1), dtype=torch.bool)
    responses = torch.zeros((4, 1), dtype=torch.long)  # all sampled action 0
    old_lp = torch.full((4, 1), -1.38629436, dtype=torch.float64)
    stu_lp = old_lp.clone()  # ratio w_i == 1.0 (unclipped)

    # Case A: Group 1 aligned (+1), Group 2 opposed (-1)
    adv_mixed = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]], dtype=torch.float64)
    loss_ad, m_ad = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s,
        teacher_dec_logits=z_t,
        dec_group_ids=dec_gid,
        dec_valid_mask=dec_valid,
        advantages=adv_mixed,
        old_log_probs=old_lp,
        student_log_probs=stu_lp,
        responses=responses,
        tau=tau,
        mode="adaptive",
    )
    loss_ad.backward()
    g_ad = z_s.grad.detach().clone()
    # Group 2 (rows 2, 3) is opposed -> alpha_2 = 0 -> exact zero group-sum gradient!
    assert g_ad[2:4, 0].sum(dim=0).abs().max().item() < 1e-10
    # Group 1 (rows 0, 1) is aligned -> alpha_1 > 0.9 -> nonzero group-sum gradient pointing in delta_bar_1!
    assert g_ad[0:2, 0].sum(dim=0).abs().max().item() > 0.1
    assert 0.45 < m_ad["actor/cov_opsd_alpha"] <= 0.55  # mean of (~1.0, 0.0) across 2 equal groups

    # Case B: All aligned -> alpha close to 1.0
    z_s_b = torch.zeros((2, 1, vocab_size), dtype=torch.float64, requires_grad=True)
    _, m_align = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_b,
        teacher_dec_logits=z_t[:2],
        dec_group_ids=torch.ones((2, 1), dtype=torch.long),
        dec_valid_mask=torch.ones((2, 1), dtype=torch.bool),
        advantages=torch.ones((2, 1), dtype=torch.float64),
        old_log_probs=old_lp[:2],
        student_log_probs=stu_lp[:2],
        responses=responses[:2],
        tau=tau,
        mode="adaptive",
    )
    assert m_align["actor/cov_opsd_cos_shared_rl"] > 0.95
    assert abs(m_align["actor/cov_opsd_alpha"] - m_align["actor/cov_opsd_cos_shared_rl"]) < 1e-10

    # Case C: All opposed -> cos < -0.95, alpha == 0.0
    _, m_opp = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_b,
        teacher_dec_logits=z_t[:2],
        dec_group_ids=torch.ones((2, 1), dtype=torch.long),
        dec_valid_mask=torch.ones((2, 1), dtype=torch.bool),
        advantages=-torch.ones((2, 1), dtype=torch.float64),
        old_log_probs=old_lp[:2],
        student_log_probs=stu_lp[:2],
        responses=responses[:2],
        tau=tau,
        mode="adaptive",
    )
    assert m_opp["actor/cov_opsd_cos_shared_rl"] < -0.95
    assert m_opp["actor/cov_opsd_alpha"] == 0.0

    # Case D: Zero-variance RL fallback (advantages == 0) -> alpha == 0.0, cos == 0.0
    _, m_zero = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_b,
        teacher_dec_logits=z_t[:2],
        dec_group_ids=torch.ones((2, 1), dtype=torch.long),
        dec_valid_mask=torch.ones((2, 1), dtype=torch.bool),
        advantages=torch.zeros((2, 1), dtype=torch.float64),
        old_log_probs=old_lp[:2],
        student_log_probs=stu_lp[:2],
        responses=responses[:2],
        tau=tau,
        mode="adaptive",
    )
    assert m_zero["actor/cov_opsd_alpha"] == 0.0
    assert m_zero["actor/cov_opsd_cos_shared_rl"] == 0.0

    # Case E: Clipped PPO ratio (A > 0 and ratio = exp(1.0) > 1 + 0.2) -> I_unclipped = 0 -> alpha == 0.0
    _, m_clip = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_b,
        teacher_dec_logits=z_t[:2],
        dec_group_ids=torch.ones((2, 1), dtype=torch.long),
        dec_valid_mask=torch.ones((2, 1), dtype=torch.bool),
        advantages=torch.ones((2, 1), dtype=torch.float64),
        old_log_probs=old_lp[:2],
        student_log_probs=old_lp[:2] + 1.0,  # ratio = e > 1.2 -> clipped!
        responses=responses[:2],
        cliprange=0.2,
        tau=tau,
        mode="adaptive",
    )
    assert m_clip["actor/cov_opsd_alpha"] == 0.0
    assert m_clip["actor/cov_opsd_cos_shared_rl"] == 0.0

    # Case F: Partial mode (partial_beta=0.35 -> alpha == 0.65)
    _, m_part = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_b,
        teacher_dec_logits=z_t[:2],
        dec_group_ids=torch.ones((2, 1), dtype=torch.long),
        dec_valid_mask=torch.ones((2, 1), dtype=torch.bool),
        advantages=-torch.ones((2, 1), dtype=torch.float64),
        old_log_probs=old_lp[:2],
        student_log_probs=stu_lp[:2],
        responses=responses[:2],
        tau=tau,
        mode="partial",
        partial_beta=0.35,
    )
    assert abs(m_part["actor/cov_opsd_alpha"] - 0.65) < 1e-10


# ---------------------------------------------------------------------------
# 5. Zero-decision-token batch edge case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["adaptive", "partial", "fixed"])
def test_5_zero_decision_token_batch_no_nan_and_valid_backward(mode):
    bsz, max_dec, vocab_size, top_k = 4, 4, 32, 8
    z_s = torch.randn((0, vocab_size), requires_grad=True)
    stu_lp = torch.randn((bsz, 10), requires_grad=True)
    t_logits = torch.zeros((bsz, max_dec, top_k))
    t_ids = torch.zeros((bsz, max_dec, top_k), dtype=torch.long)
    dec_pos = torch.zeros((bsz, max_dec), dtype=torch.long)
    dec_gid = torch.zeros((bsz, max_dec), dtype=torch.long)
    dec_valid = torch.zeros((bsz, max_dec), dtype=torch.bool)

    loss, metrics = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s,
        teacher_dec_logits=t_logits,
        dec_group_ids=dec_gid,
        dec_valid_mask=dec_valid,
        advantages=torch.randn((bsz, 10)),
        old_log_probs=torch.randn((bsz, 10)),
        student_log_probs=stu_lp,
        responses=torch.randint(0, vocab_size, (bsz, 10)),
        dec_positions=dec_pos,
        teacher_dec_ids=t_ids,
        tau=2.5,
        mode=mode,
        vocab_size=vocab_size,
    )
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert stu_lp.grad is not None and torch.isfinite(stu_lp.grad).all()
    assert torch.all(stu_lp.grad == 0.0)
    assert metrics["actor/cov_opsd_dec_count"] == 0.0
    assert metrics["actor/cov_opsd_alpha"] == 0.0
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())


# ---------------------------------------------------------------------------
# 6. End-to-end DataParallelPPOActor: Cov-OPSD (all modes), Pure OPSD, Pure Cov-OPSD
# ---------------------------------------------------------------------------


def _make_actor_and_batch(
    projection_mode: str,
    pg_loss_coef: float = 1.0,
    cov_opsd_mode: str = "adaptive",
    cov_opsd_other_coef: float = 0.001,
    zero_dec_tokens: bool = False,
):
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab_size, bsz, prompt_len, resp_len, max_dec, top_k = 32, 4, 6, 8, 4, 10
    model = TinyCausalLM(vocab_size=vocab_size, hidden_dim=16).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    cfg = _DictConfig(
        {
            "use_remove_padding": False,
            "use_fused_kernels": False,
            "ulysses_sequence_parallel_size": 1,
            "use_torch_compile": False,
            "grad_clip": 1.0,
            "clip_ratio": 0.2,
            "clip_ratio_low": 0.2,
            "clip_ratio_high": 0.2,
            "clip_ratio_c": 3.0,
            "entropy_coeff": 0.0,
            "loss_agg_mode": "token-mean",
            "policy_loss": {"loss_mode": "vanilla"},
            "use_kl_loss": False,
            "kl_loss_coef": 0.0,
            "kl_loss_type": "low_var_kl",
            "ppo_epochs": 1,
            "ppo_mini_batch_size": bsz,
            "ppo_micro_batch_size_per_gpu": 2,
            "use_dynamic_bsz": False,
            "use_cord_loss": True,
            "cord_recipe": "skillsd",
            "cord_projection_mode": projection_mode,
            "pg_loss_coef": pg_loss_coef,
            "cov_opsd_mode": cov_opsd_mode,
            "cov_opsd_tau": 2.5,
            "cov_opsd_partial_beta": 0.5,
            "cov_opsd_rl_eps": 1e-6,
            "cov_opsd_dec_coef": 0.05,
            "cov_opsd_other_coef": cov_opsd_other_coef,
            "cov_opsd_top_k": top_k,
            "cov_opsd_max_dec": max_dec,
        }
    )
    actor = dp_actor_mod.DataParallelPPOActor(cfg, model, optimizer)
    actor.device_name = device.type

    prompt_ids = torch.randint(1, vocab_size, (bsz, prompt_len), device=device)
    responses = torch.randint(1, vocab_size, (bsz, resp_len), device=device)
    input_ids = torch.cat([prompt_ids, responses], dim=1)
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.arange(prompt_len + resp_len, device=device).unsqueeze(0).expand(bsz, -1).clone()

    dec_mask = torch.zeros((bsz, resp_len), dtype=torch.long, device=device)
    if not zero_dec_tokens:
        dec_mask[:, 1] = 1
        dec_mask[:, 4] = 2
    dec_pos, dec_gid, dec_valid = cord_utils.pack_decision_positions(dec_mask, max_dec_per_traj=max_dec)

    # First run compute_log_prob with return_dec_logits=True on a slightly perturbed teacher model
    teacher_model = TinyCausalLM(vocab_size=vocab_size, hidden_dim=16).to(device)
    teacher_actor = dp_actor_mod.DataParallelPPOActor(cfg, teacher_model, None)
    teacher_actor.device_name = device.type
    t_dp = DataProtoCls.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": responses,
            "dec_positions": dec_pos,
            "dec_valid_mask": dec_valid,
        },
        meta_info={
            "micro_batch_size": 2,
            "temperature": 1.0,
            "use_dynamic_bsz": False,
            "cov_opsd_top_k": top_k,
            "cov_opsd_action_head_ids": (1, 2, 3),
        },
    )
    t_lp, _, dec_out = teacher_actor.compute_log_prob(t_dp, calculate_entropy=True, return_dec_logits=True)

    # Compute student old_log_probs
    s_old_lp, _ = actor.compute_log_prob(t_dp, calculate_entropy=True, return_dec_logits=False)

    # Verify exact logit alignment between compute_log_prob's teacher_dec_logits and direct model forward!
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        direct_logits = teacher_model(input_ids).logits[:, -resp_len - 1 : -1, :].float()
        if not zero_dec_tokens:
            for b in range(bsz):
                for m in range(2):
                    pos = int(dec_pos[b, m].item())
                    ids = dec_out["teacher_dec_ids"][b, m]
                    assert torch.allclose(dec_out["teacher_dec_logits"][b, m], direct_logits[b, pos, ids], atol=1e-4)

    advantages = torch.tensor([[1.0], [-1.0], [0.5], [-0.5]], device=device).expand(bsz, resp_len).clone()
    batch = DataProtoCls.from_dict(
        tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": responses,
            "old_log_probs": s_old_lp,
            "advantages": advantages,
            "teacher_log_probs": t_lp,
            "dec_positions": dec_pos,
            "dec_group_ids": dec_gid,
            "dec_valid_mask": dec_valid,
            "teacher_dec_ids": dec_out["teacher_dec_ids"],
            "teacher_dec_logits": dec_out["teacher_dec_logits"],
        },
        meta_info={"temperature": 1.0, "multi_turn": False},
    )
    return actor, model, batch, device


@pytest.mark.parametrize(
    "projection_mode,pg_loss_coef,cov_mode,other_coef,zero_dec",
    [
        ("cov_opsd", 1.0, "adaptive", 0.001, False),
        ("cov_opsd", 1.0, "partial", 0.001, False),
        ("cov_opsd", 1.0, "fixed", 0.001, False),
        ("cov_opsd", 0.0, "fixed", 0.001, False),      # pure_cov_opsd
        ("cov_opsd", 0.0, "fixed", 0.0, True),         # 0-dec + pg=0 + other=0 edge case
        ("none", 0.0, "adaptive", 0.001, False),       # pure_opsd (pg_loss_coef=0.0)
        ("none", 1.0, "adaptive", 0.001, False),       # skillsd_base (vanilla GRPO+OPSD)
    ],
)
def test_6_dp_actor_update_policy_cov_opsd_and_pure_opsd(
    projection_mode, pg_loss_coef, cov_mode, other_coef, zero_dec
):
    actor, model, batch, device = _make_actor_and_batch(
        projection_mode=projection_mode,
        pg_loss_coef=pg_loss_coef,
        cov_opsd_mode=cov_mode,
        cov_opsd_other_coef=other_coef,
        zero_dec_tokens=zero_dec,
    )
    orig_weight = model.lm_head.weight.detach().clone()

    # Patch get_torch_device().current_device() to active test device (cuda if available, else cpu)
    orig_get_dev = dp_actor_mod.get_torch_device
    dp_actor_mod.get_torch_device = lambda: SimpleNamespace(current_device=lambda: device)
    try:
        metrics = actor.update_policy(batch)
    finally:
        dp_actor_mod.get_torch_device = orig_get_dev

    assert "actor/grad_norm" in metrics
    for k, vals in metrics.items():
        vals_list = vals if isinstance(vals, list) else [vals]
        for v in vals_list:
            assert torch.isfinite(torch.tensor(v)), f"Non-finite metric {k}={v}"

    if projection_mode == "cov_opsd":
        for req_key in (
            "actor/cov_opsd_alpha",
            "actor/cov_opsd_cos_shared_rl",
            "actor/cov_opsd_dec_count",
            "actor/cov_opsd_shared_energy_ratio",
            "actor/cov_opsd_cond_loss",
        ):
            assert req_key in metrics, f"Missing metric {req_key}"

    # Verify parameter updates actually happened (except the degenerate all-zero loss edge case)
    delta_w = (model.lm_head.weight.detach() - orig_weight).abs().max().item()
    if zero_dec and pg_loss_coef == 0.0 and other_coef == 0.0:
        assert delta_w == 0.0
    else:
        assert delta_w > 0.0, f"Expected non-zero weight update for {projection_mode} (pg={pg_loss_coef})"


def test_7_pure_opsd_zero_pg_independence_from_advantages():
    """Confirm pure_opsd (pg_loss_coef=0.0) produces identical weight updates regardless of advantages."""
    actor1, model1, batch1, device1 = _make_actor_and_batch("none", pg_loss_coef=0.0)
    actor2, model2, batch2, device2 = _make_actor_and_batch("none", pg_loss_coef=0.0)
    batch2.batch["advantages"] = -50.0 * batch1.batch["advantages"]

    orig_get_dev = dp_actor_mod.get_torch_device
    dp_actor_mod.get_torch_device = lambda: SimpleNamespace(current_device=lambda: device1)
    try:
        actor1.update_policy(batch1)
        actor2.update_policy(batch2)
    finally:
        dp_actor_mod.get_torch_device = orig_get_dev

    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-7), "pure_opsd must be 100% invariant to advantages!"


def test_8_rmpad_decision_index_alignment_math():
    """Verify the exact searchsorted rmpad alignment formula against padded [:, -resp_len-1:-1]."""
    bsz, prompt_len, resp_len = 3, 5, 6
    seqlen = prompt_len + resp_len
    # Left-padded prompts + right-padded responses
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0],  # prompt len 3, resp len 4
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # full
            [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],  # prompt len 4, resp len 2
        ],
        dtype=torch.long,
    )
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    # Create unique sentinel logits per (b, s)
    full_logits = torch.arange(bsz * seqlen, dtype=torch.float32).view(bsz, seqlen, 1).expand(bsz, seqlen, 4).clone()
    logits_rmpad = full_logits.reshape(-1, 4)[indices]
    expected_resp_logits = full_logits[:, -resp_len - 1 : -1, :]

    dec_pos = torch.tensor([[0, 3], [2, 5], [0, 1]], dtype=torch.long)
    dec_valid = torch.tensor([[True, True], [True, True], [True, True]], dtype=torch.bool)

    b_dec, m_dec = torch.nonzero(dec_valid, as_tuple=True)
    resp_start = seqlen - resp_len - 1
    pos_dec = dec_pos[b_dec, m_dec].long()
    target_flat = (b_dec * seqlen + (resp_start + pos_dec)).to(dtype=indices.dtype)
    found_idx = torch.searchsorted(indices, target_flat)
    in_bounds = found_idx < indices.numel()
    safe_idx = found_idx.clamp(max=indices.numel() - 1)
    matched = in_bounds & (indices[safe_idx] == target_flat)
    assert matched.all(), "All valid decision tokens must match in rmpad indices"
    gathered = logits_rmpad[safe_idx[matched]]
    expected = expected_resp_logits[b_dec, pos_dec]
    assert torch.equal(gathered, expected)


def test_9_distributed_all_reduce_zero_rank_safety(monkeypatch):
    """Simulate 2-rank FSDP where rank 0 has 0 decision tokens and rank 1 has 3 decision tokens.

    Verifies:
      - Unconditional all_reduce executes the exact same number of collectives on both ranks (zero deadlock).
      - Rank 0 produces finite attached zero loss & zero grads with no div-by-zero NaN.
      - Rank 1's gradient divided by world_size matches the exact single-rank global mean!
    """
    torch.manual_seed(7)
    vocab_size, tau = 8, 2.5
    z_s_r1 = torch.randn((3, 1, vocab_size), dtype=torch.float64, requires_grad=True)
    z_t_r1 = torch.randn((3, 1, vocab_size), dtype=torch.float64)
    gid_r1 = torch.ones((3, 1), dtype=torch.long)
    val_r1 = torch.ones((3, 1), dtype=torch.bool)
    adv_r1 = torch.tensor([[1.0], [-0.5], [0.2]], dtype=torch.float64)
    old_lp_r1 = torch.full((3, 1), -2.0, dtype=torch.float64)
    stu_lp_r1 = old_lp_r1.clone()
    resp_r1 = torch.tensor([[0], [1], [2]], dtype=torch.long)

    # Single-rank reference gradient on the 3 global decision tokens
    z_s_ref = z_s_r1.detach().clone().requires_grad_(True)
    loss_ref, m_ref = cord_utils.compute_conditional_opsd_loss(
        student_dec_logits=z_s_ref,
        teacher_dec_logits=z_t_r1,
        dec_group_ids=gid_r1,
        dec_valid_mask=val_r1,
        advantages=adv_r1,
        old_log_probs=old_lp_r1,
        student_log_probs=stu_lp_r1,
        responses=resp_r1,
        tau=tau,
        mode="adaptive",
    )
    loss_ref.backward()

    # Now simulate world_size=2 where rank 0 has 0 decision tokens and rank 1 has all 3.
    # Because rank 0 contributes exact zeros to all_reduce, the summed buffers equal rank 1's buffers.
    r0_calls, r1_calls = [], []

    def _run_rank(calls_log, z_s, z_t, gid, val, adv, olp, slp, resp):
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

        def _fake_all_reduce(tensor, op=None):
            calls_log.append(tuple(tensor.shape))
            # Global sum equals rank 1's contribution (rank 0 adds zeros)
            return None

        monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
        return cord_utils.compute_conditional_opsd_loss(
            student_dec_logits=z_s,
            teacher_dec_logits=z_t,
            dec_group_ids=gid,
            dec_valid_mask=val,
            advantages=adv,
            old_log_probs=olp,
            student_log_probs=slp,
            responses=resp,
            tau=tau,
            mode="adaptive",
        )

    # Rank 0 (0 decision tokens)
    z_s_r0 = torch.zeros((2, 1, vocab_size), dtype=torch.float64, requires_grad=True)
    slp_r0 = torch.zeros((2, 1), dtype=torch.float64, requires_grad=True)
    loss_r0, m_r0 = _run_rank(
        r0_calls,
        z_s_r0,
        torch.zeros((2, 1, vocab_size), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.long),
        torch.zeros((2, 1), dtype=torch.bool),
        torch.zeros((2, 1), dtype=torch.float64),
        torch.zeros((2, 1), dtype=torch.float64),
        slp_r0,
        torch.zeros((2, 1), dtype=torch.long),
    )
    loss_r0.backward()
    assert torch.isfinite(loss_r0) and loss_r0.item() == 0.0
    assert slp_r0.grad is not None and torch.all(slp_r0.grad == 0.0)

    # Rank 1 (3 decision tokens)
    loss_r1, m_r1 = _run_rank(
        r1_calls, z_s_r1, z_t_r1, gid_r1, val_r1, adv_r1, old_lp_r1, stu_lp_r1, resp_r1
    )
    loss_r1.backward()

    # Exact same collective sequence & shapes on both ranks -> zero deadlock!
    assert r0_calls == r1_calls and len(r0_calls) == 4
    # FSDP averages grads across world_size=2: (grad_r0 + grad_r1) / 2 == grad_ref!
    assert torch.allclose(z_s_r1.grad / 2.0, z_s_ref.grad, atol=1e-10)
    assert abs(m_r1["actor/cov_opsd_alpha"] - m_ref["actor/cov_opsd_alpha"]) < 1e-10

