#!/usr/bin/env python3
"""Unit tests for ALFWorld Path A vs Path B controls:
  - `skillsd_shuffled` (0%-self-match derangement keeping general_skills.md intact)
  - `teacher_free_k1` (CORD App. B.2 unweighted k1, exact zero teacher dependence)
  - `teacher_free_randsign` (zero-mean unit-magnitude random-sign perturbation)
  - Zero regression on `pure_grpo`, `skillsd_base`, `skillsd_cord`, `skillsd_code_local`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _import_verl_modules():
    """Import real verl.trainer.ppo modules without shadowing core_algos during multi-file pytest."""
    try:
        from verl.trainer.ppo import cord_utils, rlsd_utils

        return cord_utils, rlsd_utils
    except ModuleNotFoundError:
        if "tensordict" not in sys.modules:
            td_stub = types.ModuleType("tensordict")
            td_stub.TensorDict = dict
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
                    pkg.DataProto = type("DataProto", (), {})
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

        _load("verl.utils.torch_functional", os.path.join("verl", "utils", "torch_functional.py"))
        _load("verl.trainer.ppo.core_algos", os.path.join("verl", "trainer", "ppo", "core_algos.py"))
        cord_utils_mod = _load("verl.trainer.ppo.cord_utils", os.path.join("verl", "trainer", "ppo", "cord_utils.py"))
        rlsd_utils_mod = _load("verl.trainer.ppo.rlsd_utils", os.path.join("verl", "trainer", "ppo", "rlsd_utils.py"))
        base_actor = _load("verl.workers.actor.base", os.path.join("verl", "workers", "actor", "base.py"))
        sys.modules["verl.workers.actor"].BasePPOActor = base_actor.BasePPOActor
        return cord_utils_mod, rlsd_utils_mod


cord_utils, rlsd_utils = _import_verl_modules()
from cord import launch as cord_launch  # noqa: E402
from cord import recipes as cord_recipes  # noqa: E402


def test_1_alfworld_derangement_zero_self_match_and_general_preserved():
    skills_dir = str(ROOT / "skills" / "alfworld")
    sp_matched = rlsd_utils.SkillProvider(skills_dir=skills_dir, skill_all=False, teacher_skill_mode="matched")
    sp_shuffled = rlsd_utils.SkillProvider(skills_dir=skills_dir, skill_all=False, teacher_skill_mode="shuffled")

    # Verify Ray/pickle serializability
    sp_rt = pickle.loads(pickle.dumps(sp_shuffled))
    assert sp_rt.teacher_skill_mode == "shuffled"
    assert sp_rt._skill_derangement == sp_shuffled._skill_derangement

    # Verify 5 distinct task skills in ALFWorld and 0% self-match in derangement
    assert len(sp_shuffled._specific_skill_names) == 5
    for k, v in sp_shuffled._skill_derangement.items():
        assert k != v, f"Self-match found in derangement: {k} -> {v}"
    assert set(sp_shuffled._skill_derangement.values()) == set(sp_shuffled._specific_skill_names)

    general_text = sp_matched.skill_contents["general_skills"]
    # Verify every ALFWorld task_type (including pick_and_place & pick_two_obj_and_place alias!)
    for task_type, real_skill in sp_matched.task_to_skill.items():
        fake_gamefile = f"json_2.1.1/valid_seen/{task_type}-Apple-None-Fridge-1/trial/game.tw-pddl"
        txt_m = sp_matched.get_privileged_info(fake_gamefile)
        txt_s = sp_shuffled.get_privileged_info(fake_gamefile)

        # General skill MUST remain intact at the start
        assert txt_m.startswith(general_text)
        assert txt_s.startswith(general_text)
        # Task-specific skill MUST be swapped to a different valid ALFWorld skill (0% self-match!)
        real_body = sp_matched.skill_contents[real_skill]
        shuf_skill = sp_shuffled._skill_derangement[real_skill]
        shuf_body = sp_matched.skill_contents[shuf_skill]
        assert real_skill != shuf_skill
        assert real_body in txt_m
        assert real_body not in txt_s, f"Real skill {real_skill} leaked into shuffled for {task_type}"
        assert shuf_body in txt_s

    # Verify all 128 real manifest entries have 0% self-match
    manifest = json.loads((ROOT / "manifests" / "alfworld_validation.json").read_text())
    self_matches = 0
    for gf in manifest:
        tm = sp_matched.get_privileged_info(gf)
        ts = sp_shuffled.get_privileged_info(gf)
        assert ts.startswith(general_text)
        if tm == ts:
            self_matches += 1
    assert self_matches == 0, f"Found {self_matches} self-matches on real ALFWorld manifest!"

    # Also verify prompt-keyword lookup path (including multi-keyword prompt like 'heat ... and put ...')
    multi_prompt = "Your task is to: heat some egg and put it in fridge."
    tm_p = sp_matched.get_privileged_info_from_prompt(multi_prompt)
    ts_p = sp_shuffled.get_privileged_info_from_prompt(multi_prompt)
    assert ts_p.startswith(general_text)
    assert sp_matched.skill_contents["heat"] in tm_p
    assert sp_matched.skill_contents["pick_and_place"] in tm_p
    assert sp_matched.skill_contents["heat"] not in ts_p
    assert sp_matched.skill_contents["pick_and_place"] not in ts_p
    print("[PASS] test_1_alfworld_derangement_zero_self_match_and_general_preserved")


def test_2_teacher_free_k1_exact_gradient_and_teacher_invariance():
    torch.manual_seed(11)
    B, T, V = 4, 9, 17
    logits = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    actions = torch.randint(0, V, (B, T))
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.float64,
    )
    coeff = cord_utils.CORD_RECIPES["teacher_free_k1"]["coefficient"]
    assert coeff == 0.001
    assert cord_utils.recipe_requires_teacher("teacher_free_k1") is False

    log_p = F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    # 1. With teacher_log_probs=None
    loss_none = coeff * cord_utils.compute_cord_loss(
        student_log_probs=log_p,
        teacher_log_probs=None,
        old_log_probs=None,
        response_mask=mask,
        recipe="teacher_free_k1",
        loss_agg_mode="token-mean",
    )
    (g_none,) = torch.autograd.grad(loss_none, logits, retain_graph=True)

    # 2. With arbitrary wildly different teacher_log_probs (must be 100% invariant!)
    t_rand1 = torch.randn(B, T, dtype=torch.float64) * 50.0
    t_rand2 = torch.randn(B, T, dtype=torch.float64) * -100.0
    loss_t1 = coeff * cord_utils.compute_cord_loss(
        student_log_probs=log_p, teacher_log_probs=t_rand1, old_log_probs=log_p.detach(),
        response_mask=mask, recipe="teacher_free_k1", loss_agg_mode="token-mean",
    )
    loss_t2 = coeff * cord_utils.compute_cord_loss(
        student_log_probs=log_p, teacher_log_probs=t_rand2, old_log_probs=log_p.detach(),
        response_mask=mask, recipe="teacher_free_k1", loss_agg_mode="token-mean",
    )
    (g_t1,) = torch.autograd.grad(loss_t1, logits, retain_graph=True)
    (g_t2,) = torch.autograd.grad(loss_t2, logits, retain_graph=True)
    assert torch.allclose(g_none, g_t1, atol=1e-15, rtol=0.0)
    assert torch.allclose(g_none, g_t2, atol=1e-15, rtol=0.0)

    # 3. Exact reference: -coeff * grad(mean_valid(log_p))
    mean_lp = (log_p * mask).sum() / mask.sum()
    (g_ref,) = torch.autograd.grad(-coeff * mean_lp, logits)
    assert torch.allclose(g_none, g_ref, atol=1e-12, rtol=1e-12)

    # 4. Also verify compute_opsd_ascent_coeff matches +coeff identically
    c_s, raw_loss = cord_utils.compute_opsd_ascent_coeff(
        student_log_probs=log_p.detach(), teacher_log_probs=None, old_log_probs=log_p.detach(),
        recipe="teacher_free_k1",
    )
    assert torch.allclose(c_s, torch.full_like(c_s, coeff), atol=1e-15)
    assert torch.allclose(raw_loss, -log_p.detach(), atol=1e-15)
    print("[PASS] test_2_teacher_free_k1_exact_gradient_and_teacher_invariance")


def test_3_teacher_free_randsign_unbiased_unit_mag_and_invariance():
    torch.manual_seed(22)
    B, T, V = 4, 8, 13
    logits = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    actions = torch.randint(0, V, (B, T))
    mask = torch.ones(B, T, dtype=torch.float64)
    mask[:, -2:] = 0.0
    coeff = cord_utils.CORD_RECIPES["teacher_free_randsign"]["coefficient"]
    assert coeff == 0.001
    assert cord_utils.recipe_requires_teacher("teacher_free_randsign") is False

    log_p = F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    # 1. Exact gradient for fixed xi & invariance to teacher_log_probs
    xi = (torch.randint(0, 2, (B, T)) * 2 - 1).double()
    assert torch.allclose(xi.abs(), torch.ones_like(xi), atol=0.0)

    loss_none = coeff * cord_utils.compute_cord_loss(
        student_log_probs=log_p, teacher_log_probs=None, old_log_probs=None,
        response_mask=mask, recipe="teacher_free_randsign", loss_agg_mode="token-mean",
        randsign_xi=xi,
    )
    loss_t = coeff * cord_utils.compute_cord_loss(
        student_log_probs=log_p, teacher_log_probs=torch.randn(B, T, dtype=torch.float64) * 99.0,
        old_log_probs=log_p.detach(), response_mask=mask, recipe="teacher_free_randsign",
        loss_agg_mode="token-mean", randsign_xi=xi,
    )
    (g_none,) = torch.autograd.grad(loss_none, logits, retain_graph=True)
    (g_t,) = torch.autograd.grad(loss_t, logits, retain_graph=True)
    assert torch.allclose(g_none, g_t, atol=1e-15, rtol=0.0)

    ref_loss = -coeff * ((xi * log_p * mask).sum() / mask.sum())
    (g_ref,) = torch.autograd.grad(ref_loss, logits, retain_graph=True)
    assert torch.allclose(g_none, g_ref, atol=1e-12, rtol=1e-12)

    # 2. Exact unit magnitude & unbiased zero mean over Monte Carlo draws of xi
    gen = torch.Generator().manual_seed(12345)
    n_draws = 4000
    grad_sum = torch.zeros_like(logits)
    # Check per-token gradient magnitude against teacher_free_k1 gradient on single-token masks
    for _ in range(n_draws):
        l_draw = coeff * cord_utils.compute_cord_loss(
            student_log_probs=log_p, teacher_log_probs=None, old_log_probs=None,
            response_mask=mask, recipe="teacher_free_randsign", loss_agg_mode="token-mean",
            randsign_generator=gen,
        )
        (g_draw,) = torch.autograd.grad(l_draw, logits, retain_graph=True)
        grad_sum += g_draw
    mean_grad = grad_sum / n_draws
    # Expected std of each entry is ~|g_k1_entry| / sqrt(n_draws) ~ 1e-5; mean must be near 0
    (g_k1,) = torch.autograd.grad(
        coeff * cord_utils.compute_cord_loss(
            student_log_probs=log_p, response_mask=mask, recipe="teacher_free_k1", loss_agg_mode="token-mean"
        ),
        logits,
    )
    rel_err = float(mean_grad.norm().item() / max(g_k1.norm().item(), 1e-12))
    assert rel_err < 0.05, f"Expected near-zero MC mean gradient, got rel_err={rel_err}"

    # Verify unit magnitude |c_s| == coeff on every token via compute_opsd_ascent_coeff
    c_s, _ = cord_utils.compute_opsd_ascent_coeff(
        student_log_probs=log_p.detach(), teacher_log_probs=None, old_log_probs=log_p.detach(),
        recipe="teacher_free_randsign",
    )
    assert torch.allclose(c_s.abs(), torch.full_like(c_s, coeff), atol=1e-15)
    print("[PASS] test_3_teacher_free_randsign_unbiased_unit_mag_and_invariance")


def test_4_existing_recipes_and_cli_plan_zero_regression():
    # 1. Existing METHOD_SPECS unchanged
    expected_existing = {
        "pure_grpo": ("none", "none", "matched"),
        "skillsd_base": ("skillsd", "none", "matched"),
        "skillsd_cord": ("skillsd", "cord", "matched"),
        "skillsd_code_local": ("skillsd", "code", "matched"),
        "sdar": ("sdar", "cord", "matched"),
    }
    expected_new = {
        "skillsd_shuffled": ("skillsd", "none", "shuffled"),
        "teacher_free_k1": ("teacher_free_k1", "none", "matched"),
        "teacher_free_randsign": ("teacher_free_randsign", "none", "matched"),
    }

    p = cord_launch.parser()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for method, (exp_rec, exp_proj, exp_sm) in {**expected_existing, **expected_new}.items():
            assert method in cord_recipes.METHOD_SPECS
            args = p.parse_args([
                "train", "--task", "alfworld", "--method", method,
                "--output-dir", str(tmp / method),
            ])
            cmd, _, _, _, _, values = cord_launch.plan(args, tmp / f"run-{method}")
            assert values["+algorithm.cord.recipe"] == exp_rec
            assert values["+algorithm.cord.projection_mode"] == exp_proj
            assert values["+algorithm.cord.teacher_skill_mode"] == exp_sm
            assert values["+trainer.save_val_traces"] is True
            assert f'+algorithm.cord.teacher_skill_mode="{exp_sm}"' in cmd

    # 2. Verify skillsd / sdar loss & ascent coeff bit-identical to pre-change formulas
    torch.manual_seed(33)
    s = -torch.rand(3, 7, dtype=torch.float64) * 3.0 - 0.1
    t = -torch.rand(3, 7, dtype=torch.float64) * 3.0 - 0.1
    o = s.clone() - 0.05
    m = torch.ones(3, 7, dtype=torch.float64)
    m[0, -2:] = 0.0

    # Reference skillsd loss
    ell = s - t
    ref_sk = (torch.exp((s - o).clamp(max=10.0)).clamp(max=2.0) * (torch.exp((-ell).clamp(max=20.0)) - 1.0 + ell) * m).sum() / m.sum()
    got_sk = cord_utils.compute_cord_loss(s, t, o, m, recipe="skillsd", loss_agg_mode="token-mean")
    assert torch.allclose(got_sk, ref_sk, atol=1e-15)

    # Reference sdar loss
    ref_sdar = (-ell * torch.sigmoid(5.0 * (t - s)) * m).sum() / m.sum()
    got_sdar = cord_utils.compute_cord_loss(s, t, o, m, recipe="sdar", loss_agg_mode="token-mean")
    assert torch.allclose(got_sdar, ref_sdar, atol=1e-15)

    # Verify recipe_requires_teacher flags
    assert cord_utils.recipe_requires_teacher("none") is False
    assert cord_utils.recipe_requires_teacher("skillsd") is True
    assert cord_utils.recipe_requires_teacher("sdar") is True
    assert cord_utils.recipe_requires_teacher("teacher_free_k1") is False
    assert cord_utils.recipe_requires_teacher("teacher_free_randsign") is False

    # Verify compute_dual_branch_diagnostics works cleanly with teacher_log_probs=None for teacher-free recipes
    z = torch.randn(3, 7, 11, dtype=torch.float64)
    a = torch.randint(0, 11, (3, 7))
    lp = F.log_softmax(z, dim=-1).gather(-1, a.unsqueeze(-1)).squeeze(-1)
    dqh, h2, q2, ex_ent = cord_utils.compute_code_vocab_stats(z.reshape(-1, 11))
    adv = torch.randn(3, 7, dtype=torch.float64)
    for rec in ("teacher_free_k1", "teacher_free_randsign"):
        diag = cord_utils.compute_dual_branch_diagnostics(
            student_log_probs=lp,
            old_log_probs=lp,
            advantages=adv,
            response_mask=m,
            dot_q_h=dqh.view(3, 7),
            h_norm2=h2.view(3, 7),
            q_norm2=q2.view(3, 7),
            exact_entropy=ex_ent.view(3, 7),
            recipe=rec,
            teacher_log_probs=None,
        )
        assert abs(diag["actor/branch_cs_p50"] - 0.001) < 1e-12
        assert diag["actor/branch_s_norm2_mean"] > 0.0
    print("[PASS] test_4_existing_recipes_and_cli_plan_zero_regression")


def test_5_dp_actor_and_trainer_teacher_skip_static_contract():
    """Verify dp_actor.py and skillsd_ray_trainer.py gate teacher_log_probs via recipe_requires_teacher."""
    trainer_src = (ROOT / "verl/trainer/ppo/skillsd_ray_trainer.py").read_text()
    actor_src = (ROOT / "verl/workers/actor/dp_actor.py").read_text()
    main_src = (ROOT / "verl/trainer/main_cord.py").read_text()
    ray_src = (ROOT / "verl/trainer/ppo/ray_trainer.py").read_text()

    assert "recipe_requires_teacher(cord_recipe)" in trainer_src
    assert 'metrics["actor/teacher_skill_shuffled"]' in trainer_src
    assert "needs_teacher = use_cord and recipe_requires_teacher(recipe)" in actor_src
    assert 'if needs_teacher:\n            select_keys.append("teacher_log_probs")' in actor_src
    assert "teacher_skill_mode=teacher_skill_mode" in main_src
    assert "if recipe not in CORD_RECIPES:" in main_src
    assert "def _dump_val_traces(" in ray_src
    print("[PASS] test_5_dp_actor_and_trainer_teacher_skip_static_contract")


def main():
    test_1_alfworld_derangement_zero_self_match_and_general_preserved()
    test_2_teacher_free_k1_exact_gradient_and_teacher_invariance()
    test_3_teacher_free_randsign_unbiased_unit_mag_and_invariance()
    test_4_existing_recipes_and_cli_plan_zero_regression()
    test_5_dp_actor_and_trainer_teacher_skip_static_contract()
    print("\nALL 5 PATH A/B CONTROL TESTS PASSED!")


if __name__ == "__main__":
    main()
