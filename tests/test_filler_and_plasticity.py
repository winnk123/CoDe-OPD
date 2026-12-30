#!/usr/bin/env python3
"""Unit tests for the two-arm WebShop 3B experiment:
  - Arm 1 (`grpo_opsd_filler`): neutral-filler teacher control (`teacher_skill_mode="filler"`),
    exact `FillerMatcher` (`|tok_diff| <= 2`), zero WebShop keyword leakage, untouched `matched` / `shuffled`,
    and strictly single-variable Hydra diff vs `skillsd_base`.
  - Arm 2 (`arm2_s60_to_grpo`): merged HF checkpoint start, fresh AdamW (`trainer.resume_mode="disable"`),
    OPSD disabled (`recipe="none"`), 90 steps, and strictly single-variable Hydra diff vs `pure_grpo`.
  - Cache reuse (`HF_HOME` / `MODELSCOPE_CACHE`), `export_hf_and_upload.py` checkpoint verification,
    and `verify_deliverables.py` filler & trace checks.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _import_rlsd_modules():
    """Import real rlsd_utils & rlsd_ray_trainer cleanly even without ray/tensordict/pandas."""
    try:
        from verl.trainer.ppo import rlsd_ray_trainer, rlsd_utils
        from verl import DataProto

        return rlsd_utils, rlsd_ray_trainer, DataProto
    except ModuleNotFoundError:
        stub_keys = (
            "tensordict",
            "ray",
            "codetiming",
            "verl",
            "verl.utils",
            "verl.utils.model",
            "verl.trainer",
            "verl.trainer.ppo",
            "verl.trainer.ppo.ray_trainer",
            "verl.trainer.ppo.rlsd_utils",
            "verl.trainer.ppo.rlsd_ray_trainer",
        )
        saved_modules = {k: sys.modules[k] for k in stub_keys if k in sys.modules}
        try:
            if "tensordict" not in sys.modules:
                td_stub = types.ModuleType("tensordict")

                class _MiniTensorDict(dict):
                    def __init__(self, d=None, batch_size=None):
                        super().__init__(d or {})
                        if batch_size is None and dict.__len__(self) > 0:
                            first = next(iter(self.values()))
                            batch_size = [first.shape[0]]
                        self.batch_size = list(batch_size or [0])

                td_stub.TensorDict = _MiniTensorDict
                sys.modules["tensordict"] = td_stub

            if "ray" not in sys.modules:
                sys.modules["ray"] = types.ModuleType("ray")
            if "codetiming" not in sys.modules:
                ct = types.ModuleType("codetiming")
                ct.Timer = object
                sys.modules["codetiming"] = ct

            td_cls = sys.modules["tensordict"].TensorDict

            class _MiniDataProto:
                def __init__(self, batch, non_tensor_batch=None, meta_info=None):
                    self.batch = batch
                    self.non_tensor_batch = non_tensor_batch or {}
                    self.meta_info = meta_info or {}

                @classmethod
                def from_dict(cls, tensors, non_tensors=None, meta_info=None):
                    return cls(td_cls(dict(tensors)), non_tensors or {}, meta_info or {})

            pkg_dirs = {
                "verl": str(ROOT / "verl"),
                "verl.utils": str(ROOT / "verl" / "utils"),
                "verl.trainer": str(ROOT / "verl" / "trainer"),
                "verl.trainer.ppo": str(ROOT / "verl" / "trainer" / "ppo"),
            }
            for name, path in pkg_dirs.items():
                if name not in sys.modules:
                    pkg = types.ModuleType(name)
                    pkg.__path__ = [path]
                    if name == "verl":
                        pkg.DataProto = _MiniDataProto
                    sys.modules[name] = pkg

            if "verl.trainer.ppo.ray_trainer" not in sys.modules:
                rt = types.ModuleType("verl.trainer.ppo.ray_trainer")
                rt.RayPPOTrainer = object
                sys.modules["verl.trainer.ppo.ray_trainer"] = rt

            if "verl.utils.model" not in sys.modules:
                um = types.ModuleType("verl.utils.model")
                um.compute_position_id_with_mask = lambda mask: (
                    torch.cumsum(mask, dim=-1).long() - 1
                ).clamp_min(0)
                sys.modules["verl.utils.model"] = um

            def _load(mod_name: str, rel_path: str):
                if mod_name in sys.modules:
                    return sys.modules[mod_name]
                spec = importlib.util.spec_from_file_location(mod_name, os.path.join(str(ROOT), rel_path))
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                return mod

            rlsd_utils_mod = _load("verl.trainer.ppo.rlsd_utils", os.path.join("verl", "trainer", "ppo", "rlsd_utils.py"))
            rlsd_trainer_mod = _load(
                "verl.trainer.ppo.rlsd_ray_trainer",
                os.path.join("verl", "trainer", "ppo", "rlsd_ray_trainer.py"),
            )
            dp_cls = sys.modules["verl"].DataProto
            return rlsd_utils_mod, rlsd_trainer_mod, dp_cls
        finally:
            # Restore sys.modules so our minimal stubs never pollute other test files in combined pytest runs.
            for k in stub_keys:
                if k in saved_modules:
                    sys.modules[k] = saved_modules[k]
                else:
                    sys.modules.pop(k, None)


rlsd_utils, rlsd_ray_trainer, DataProtoCls = _import_rlsd_modules()
from cord import launch as cord_launch  # noqa: E402
from cord import recipes as cord_recipes  # noqa: E402


class _WordRegexTokenizer:
    """Deterministic subword-like tokenizer splitting punctuation, newlines, and words cleanly."""

    _TOKEN_RE = re.compile(r"\n+|[^\s\w]|[\w]+|\s+")

    def __init__(self):
        self.pad_token_id = 0
        self._s2i: dict[str, int] = {"<pad>": 0}
        self._i2s: dict[int, str] = {0: "<pad>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for piece in self._TOKEN_RE.findall(text):
            tid = self._s2i.get(piece)
            if tid is None:
                tid = len(self._s2i)
                self._s2i[piece] = tid
                self._i2s[tid] = piece
            ids.append(tid)
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t == self.pad_token_id:
                continue
            out.append(self._i2s.get(t, ""))
        return "".join(out)


def test_1_filler_matcher_exact_token_budget_across_all_webshop_skills():
    tok = _WordRegexTokenizer()
    matcher = rlsd_utils.FillerMatcher(tok)
    sp = rlsd_utils.SkillProvider(skills_dir=str(ROOT / "skills" / "webshop"), teacher_skill_mode="filler")

    sample_prompts = [
        "Instruction: Find me a pair of black running shoes size 9 under 60 dollars. Available actions: search[query]",
        "Instruction: I need wireless bluetooth headphones with noise cancellation. Available actions: click[b07xyz1234]",
        "Instruction: Looking for a red cotton t-shirt large. Available actions: click[buy now]",
        "Instruction: Find an organic shampoo bottle 16 oz. Available actions: click[back to search]",
        "Instruction: Find a modern wooden lamp for my bedroom living room decor.",
        "Instruction: Find a leather wallet watch belt gift set.",
        "Instruction: Find a random uncategorized item.",
    ]

    # Verify neutral filler paragraphs contain zero WebShop UI/shopping directives
    joined_filler = " ".join(rlsd_utils.NEUTRAL_FILLER_PARAGRAPHS).lower()
    for forbidden in ("webshop", "buy now", "click[", "search[", "back to search", "<action>"):
        assert forbidden not in joined_filler, f"Forbidden WebShop keyword {forbidden!r} found in filler prose!"
    for forbidden_word in ("price", "cart", "product", "shopping"):
        assert not re.search(rf"\b{re.escape(forbidden_word)}\b", joined_filler), (
            f"Forbidden WebShop word {forbidden_word!r} found in filler prose!"
        )

    for prompt in sample_prompts:
        skill_text = sp.get_privileged_info_from_prompt(prompt)
        filler_prompt, filler_text, tok_diff = matcher.build_filler_prompt_str(skill_text, prompt)
        assert abs(tok_diff) <= 2, f"Filler tok_diff={tok_diff} exceeded +-2!"
        assert filler_prompt.startswith("[Privileged Skill Information]\n")
        assert filler_prompt.endswith(f"\n\n{prompt}")
        assert filler_text != skill_text
        assert "click[" not in filler_text.lower()


def test_2_build_teacher_batch_filler_vs_matched_and_shuffled_untouched():
    tok = _WordRegexTokenizer()
    skills_dir = str(ROOT / "skills" / "webshop")
    sp_matched = rlsd_utils.SkillProvider(skills_dir=skills_dir, teacher_skill_mode="matched")
    sp_shuffled = rlsd_utils.SkillProvider(skills_dir=skills_dir, teacher_skill_mode="shuffled")
    sp_filler = rlsd_utils.SkillProvider(skills_dir=skills_dir, teacher_skill_mode="filler")

    # Filler SkillProvider must select the EXACT same underlying skill_text as matched (so length matching is exact)
    p0 = "Instruction: Find me red running shoes size 10 under 50 dollars."
    p1 = "Instruction: Find me bluetooth wireless headphones."
    assert sp_filler.get_privileged_info_from_prompt(p0) == sp_matched.get_privileged_info_from_prompt(p0)
    assert sp_shuffled.get_privileged_info_from_prompt(p0) != sp_matched.get_privileged_info_from_prompt(p0)

    # Build a synthetic batch of 2 prompts + responses
    p_ids_list = [tok.encode(p0), tok.encode(p1)]
    r_ids_list = [tok.encode("<action>search[red running shoes]</action>"), tok.encode("<action>search[headphones]</action>")]
    max_p = max(len(x) for x in p_ids_list)
    max_r = max(len(x) for x in r_ids_list)

    inp_rows, mask_rows, resp_rows = [], [], []
    for p_ids, r_ids in zip(p_ids_list, r_ids_list):
        pad_p = max_p - len(p_ids)
        pad_r = max_r - len(r_ids)
        p_t = torch.tensor([0] * pad_p + p_ids, dtype=torch.long)
        pm_t = torch.tensor([0] * pad_p + [1] * len(p_ids), dtype=torch.long)
        r_t = torch.tensor(r_ids + [0] * pad_r, dtype=torch.long)
        rm_t = torch.tensor([1] * len(r_ids) + [0] * pad_r, dtype=torch.long)
        inp_rows.append(torch.cat([p_t, r_t]))
        mask_rows.append(torch.cat([pm_t, rm_t]))
        resp_rows.append(r_t)

    batch = DataProtoCls.from_dict(
        tensors={
            "input_ids": torch.stack(inp_rows),
            "attention_mask": torch.stack(mask_rows),
            "responses": torch.stack(resp_rows),
        }
    )

    max_prompt_length = 4096
    tb_matched = rlsd_ray_trainer.build_teacher_batch(batch, sp_matched, tok, max_prompt_length=max_prompt_length)
    stats_filler: dict = {}
    tb_filler = rlsd_ray_trainer.build_teacher_batch(
        batch, sp_filler, tok, max_prompt_length=max_prompt_length, stats_out=stats_filler
    )

    assert "teacher_filler_max_tok_diff" in stats_filler
    assert stats_filler["teacher_filler_max_tok_diff"] <= 2.0
    assert torch.equal(tb_matched.batch["responses"], tb_filler.batch["responses"])

    for i in range(2):
        m_len = int(tb_matched.batch["attention_mask"][i, :max_prompt_length].sum().item())
        f_len = int(tb_filler.batch["attention_mask"][i, :max_prompt_length].sum().item())
        assert abs(f_len - m_len) <= 2, f"Row {i}: filler prompt len {f_len} vs matched {m_len}"
        # Prompt token contents MUST differ (neutral prose vs WebShop skills), but start with same header
        f_valid = tb_filler.batch["input_ids"][i, :max_prompt_length][tb_filler.batch["attention_mask"][i, :max_prompt_length].bool()]
        f_text = tok.decode(f_valid.tolist())
        assert f_text.startswith("[Privileged Skill Information]\n")
        assert (p0 if i == 0 else p1) in f_text
        assert "Continental river deltas" in f_text


def test_3_single_variable_hydra_diff_arm1_and_arm2():
    """Verify Arm 1 vs skillsd_base and Arm 2 vs pure_grpo are strictly single-variable."""
    p = cord_launch.parser()

    def _plan_vals(cli_args: list[str]) -> dict:
        args = p.parse_args(cli_args)
        args.output_dir = Path("/tmp/test_two_arm_out")
        _, _, _, _, _, vals = cord_launch.plan(args, Path("/tmp/test_two_arm_out/runs/train-test"))
        return vals

    common = [
        "train",
        "--task", "webshop",
        "--gpus", "8",
        "--tensor-parallel", "1",
        "--micro-batch-size", "4",
        "--logprob-micro-batch-size", "8",
        "--mini-batch-size", "64",
        "--train-batch-size", "16",
        "--val-batch-size", "128",
        "--rollout-n", "8",
        "--lr", "1e-6",
        "--kl-loss-coef", "0.01",
        "--max-prompt-length", "4096",
        "--max-response-length", "512",
        "--max-steps", "15",
        "--save-freq", "30",
        "--test-freq", "10",
        "--seed", "0",
        "--gpu-memory-utilization", "0.55",
    ]

    v_skillsd = _plan_vals(common + ["--method", "skillsd_base", "--steps", "150", "--experiment-name", "exp"])
    v_filler = _plan_vals(common + ["--method", "grpo_opsd_filler", "--steps", "150", "--experiment-name", "exp"])
    diff_arm1 = {k: (v_skillsd[k], v_filler[k]) for k in set(v_skillsd) | set(v_filler) if v_skillsd.get(k) != v_filler.get(k)}
    assert diff_arm1 == {"+algorithm.cord.teacher_skill_mode": ("matched", "filler")}, (
        f"Arm 1 MUST differ from skillsd_base ONLY in teacher_skill_mode! Found extra diffs: {diff_arm1}"
    )

    arm2_ckpt = "/data/cache/webshop_cov_opsd_3b_skillsd_base_step60"
    v_grpo = _plan_vals(common + ["--method", "pure_grpo", "--steps", "150", "--experiment-name", "exp"])
    v_arm2 = _plan_vals(
        common + ["--method", "arm2_s60_to_grpo", "--model", arm2_ckpt, "--steps", "90", "--experiment-name", "exp"]
    )
    diff_arm2 = {k: (v_grpo[k], v_arm2[k]) for k in set(v_grpo) | set(v_arm2) if v_grpo.get(k) != v_arm2.get(k)}
    assert diff_arm2 == {
        "actor_rollout_ref.model.path": (cord_recipes.MODEL, arm2_ckpt),
        "trainer.total_epochs": (150, 90),
    }, f"Arm 2 MUST differ from pure_grpo ONLY in model.path and total_epochs! Found extra diffs: {diff_arm2}"
    assert v_arm2["trainer.resume_mode"] == "disable", "Arm 2 MUST start with fresh AdamW optimizer (resume_mode=disable)"
    assert v_arm2["+algorithm.cord.recipe"] == "none"
    assert v_arm2["+algorithm.cord.projection_mode"] == "none"
    assert v_arm2["+algorithm.rsi.enabled"] is False
    assert v_arm2["+trainer.save_val_traces"] is True


def test_4_cache_reuse_and_verify_hf_checkpoint_and_deliverables():
    """Verify HF_HOME/MODELSCOPE_CACHE preservation, HF checkpoint validation, and filler deliverables check."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 1. runtime_env preserves caller HF_HOME & MODELSCOPE_CACHE
        custom_hf = tmp_path / "shared_hf"
        custom_ms = tmp_path / "shared_ms"
        old_hf = os.environ.get("HF_HOME")
        old_ms = os.environ.get("MODELSCOPE_CACHE")
        os.environ["HF_HOME"] = str(custom_hf)
        os.environ["MODELSCOPE_CACHE"] = str(custom_ms)
        try:
            env = cord_launch.runtime_env(tmp_path / "arm_out")
            assert env["HF_HOME"] == str(custom_hf)
            assert env["MODELSCOPE_CACHE"] == str(custom_ms)
        finally:
            if old_hf is None:
                os.environ.pop("HF_HOME", None)
            else:
                os.environ["HF_HOME"] = old_hf
            if old_ms is None:
                os.environ.pop("MODELSCOPE_CACHE", None)
            else:
                os.environ["MODELSCOPE_CACHE"] = old_ms

        # 2. verify_hf_checkpoint_dir validates config, tokenizer, and safetensors index shards
        spec = importlib.util.spec_from_file_location("export_hf_and_upload", str(ROOT / "scripts" / "export_hf_and_upload.py"))
        export_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(export_mod)

        ckpt_dir = tmp_path / "fake_hf_ckpt"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text('{"model_type": "qwen2"}')
        (ckpt_dir / "tokenizer_config.json").write_text("{}")
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}})
        )
        with pytest.raises(FileNotFoundError):
            export_mod.verify_hf_checkpoint_dir(ckpt_dir)
        (ckpt_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
        assert export_mod.verify_hf_checkpoint_dir(ckpt_dir) == ckpt_dir

        # 3. verify_deliverables.py enforces filler metrics & traces
        v_spec = importlib.util.spec_from_file_location("verify_deliverables", str(ROOT / "scripts" / "verify_deliverables.py"))
        verify_mod = importlib.util.module_from_spec(v_spec)
        v_spec.loader.exec_module(verify_mod)

        arm_out = tmp_path / "grpo_opsd_filler"
        tr = arm_out / "runs" / "train-20261230"
        ev = arm_out / "runs" / "evaluate-20261230" / "evaluation"
        (ev / "traces").mkdir(parents=True)
        tr.mkdir(parents=True)
        for fname in ("config.json", "command.txt", "provenance.json", "run.log"):
            (tr / fname).write_text("ok\n")
        (tr / "metrics.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "step": s,
                        "actor/teacher_skill_filler": 1.0,
                        "actor/teacher_filler_max_tok_diff": 1.0,
                    }
                )
                for s in range(1, 31)
            )
            + "\n"
        )
        actor_dir = arm_out / "checkpoints" / "global_step_30" / "actor"
        actor_dir.mkdir(parents=True)
        for r in range(8):
            (actor_dir / f"model_world_size_8_rank_{r}.pt").write_bytes(b"shard")
        (ev / "summary.json").write_text(json.dumps({"num_passes": 4, "metrics": {"val/success_rate": {"mean": 0.5}}}))
        (ev / "per_pass.json").write_text(json.dumps({"num_passes": 4, "passes": []}))
        # Missing traces should fail
        assert verify_mod.check_run(arm_out, expected_steps=30, expected_gpus=8, method="grpo_opsd_filler", required_ckpt_steps=[30], require_eval=True) == 1
        # Adding trace passes
        (ev / "traces" / "pass_1.jsonl").write_text('{"episode": 0}\n')
        assert verify_mod.check_run(arm_out, expected_steps=30, expected_gpus=8, method="grpo_opsd_filler", required_ckpt_steps=[30], require_eval=True) == 0
        # Removing evaluate-* fails when require_eval=True (prevents resume skipping failed eval)
        import shutil
        shutil.rmtree(arm_out / "runs" / "evaluate-20261230")
        assert verify_mod.check_run(arm_out, expected_steps=30, expected_gpus=8, method="grpo_opsd_filler", required_ckpt_steps=[30], require_eval=True) == 1


def test_5_bare_zero_env_dry_run_launcher():
    """Rule 1: Zero-env bare DRY_RUN=1 bash scripts/run_webshop_filler_and_plasticity.sh resolves exact target defaults."""
    launcher = ROOT / "scripts" / "run_webshop_filler_and_plasticity.sh"
    assert launcher.is_file()

    # Strip all experiment-related env vars to guarantee true zero-env bare execution
    clean_env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL")}
    clean_env["DRY_RUN"] = "1"
    clean_env["PYTHON_BIN"] = sys.executable

    proc = subprocess.run(
        ["bash", str(launcher)],
        cwd=str(ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Bare DRY_RUN=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out = proc.stdout
    assert "TASK             : webshop" in out
    assert "ARMS             : grpo_opsd_filler arm2_s60_to_grpo" in out
    assert "GPUS=8 | TP=1 | MICRO_BS=4 | LOGPROB_BS=8 | MEM=0.55" in out
    assert "param_offload=0, optimizer_offload=0" in out
    assert "MODELSCOPE_REPO  : zcy12333/CoDe-OPD-StageA-WebShop/webshop_filler_plasticity_3b_s0" in out
    assert "LIVE_UPLOAD=1 (interval=600s, ckpts=1)" in out
    assert '"+algorithm.cord.teacher_skill_mode": "filler"' in out
    assert '"trainer.resume_mode": "disable"' in out
    assert '"trainer.total_epochs": 150' in out
    assert '"trainer.total_epochs": 90' in out
    assert '"data.val_batch_size": 500' in out
    assert '"trainer.val_repeat_n": 4' in out


def test_6_live_upload_token_compat_and_watcher_lifecycle():
    """Verify MODELSCOPE_TOKEN fallback, live watcher pack/skip/update/shutdown, and zero orphan PIDs."""
    import tarfile

    launcher = ROOT / "scripts" / "run_webshop_filler_and_plasticity.sh"

    # (a) MODELSCOPE_TOKEN fallback in export_hf_and_upload.py and launcher DRY_RUN=1
    spec = importlib.util.spec_from_file_location("export_hf_and_upload", str(ROOT / "scripts" / "export_hf_and_upload.py"))
    export_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_mod)

    old_api = os.environ.pop("MODELSCOPE_API_TOKEN", None)
    old_tok = os.environ.pop("MODELSCOPE_TOKEN", None)
    try:
        os.environ["MODELSCOPE_TOKEN"] = "fallback_tok_123"
        assert export_mod.resolve_modelscope_token() == "fallback_tok_123"
        os.environ["MODELSCOPE_API_TOKEN"] = "primary_tok_456"
        assert export_mod.resolve_modelscope_token() == "primary_tok_456"
    finally:
        os.environ.pop("MODELSCOPE_API_TOKEN", None)
        os.environ.pop("MODELSCOPE_TOKEN", None)
        if old_api is not None:
            os.environ["MODELSCOPE_API_TOKEN"] = old_api
        if old_tok is not None:
            os.environ["MODELSCOPE_TOKEN"] = old_tok

    clean_env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL")}
    clean_env["DRY_RUN"] = "1"
    clean_env["PYTHON_BIN"] = sys.executable
    clean_env["MODELSCOPE_TOKEN"] = "tok_compat_check"
    proc_tok = subprocess.run(["bash", str(launcher)], cwd=str(ROOT), env=clean_env, capture_output=True, text=True)
    assert proc_tok.returncode == 0
    assert "MODELSCOPE_REPO  : zcy12333/CoDe-OPD-StageA-WebShop/webshop_filler_plasticity_3b_s0 (token_set=yes)" in proc_tok.stdout
    assert "LIVE_UPLOAD=1 (interval=600s, ckpts=1)" in proc_tok.stdout

    # (b) End-to-end live watcher test with stub uploader script (zero network calls)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        out_base = tmp_path / "out_base"
        out_root = out_base / "qwen2.5-3b-instruct_webshop_s0"
        arm_dir = out_root / "grpo_opsd_filler"
        train_dir = arm_dir / "runs" / "train-20261230"
        train_dir.mkdir(parents=True)
        (train_dir / "metrics.jsonl").write_text('{"step": 1, "loss": 0.5}\n', encoding="utf-8")
        (train_dir / "run.log").write_text("step 1 ok\n", encoding="utf-8")

        upload_log = tmp_path / "stub_uploads.jsonl"
        stub_uploader = tmp_path / "stub_uploader.py"
        stub_uploader.write_text(
            "import json, os, sys\n"
            f"log_path = {str(upload_log)!r}\n"
            "with open(log_path, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'argv': sys.argv[1:], 'token': os.environ.get('MODELSCOPE_API_TOKEN', '')}) + '\\n')\n",
            encoding="utf-8",
        )

        # Harness bash script sources launcher helpers, starts watcher (interval=1s),
        # verifies: upload #1 -> unchanged skip -> metrics update -> upload #2 -> clean stop (0 orphan PIDs).
        harness = f"""
set -euo pipefail
export LIVE_UPLOAD_TEST_ONLY=1
export OUT_ROOT_BASE="{out_base}"
export MODELSCOPE_TOKEN="stub_secret_token"
export LIVE_UPLOAD=1
export LIVE_UPLOAD_INTERVAL=1
export PYTHON_BIN="{sys.executable}"
export EXPORT_UPLOAD_SCRIPT="{stub_uploader}"
source "{launcher}"
start_live_upload_watcher "grpo_opsd_filler" "{arm_dir}"
WPID="${{LIVE_UPLOAD_PID}}"
echo "WPID=${{WPID}}"
# Wait for first upload (at t~1s)
for _ in $(seq 1 30); do
  [[ -f "{upload_log}" ]] && break
  sleep 0.2
done
# Sleep past another interval with NO changes -> must skip duplicate upload
sleep 1.6
COUNT_AFTER_SKIP="$(wc -l < "{upload_log}" | tr -d ' ')"
echo "COUNT_AFTER_SKIP=${{COUNT_AFTER_SKIP}}"
# Mutate metrics.jsonl -> must trigger second upload
echo '{{"step": 2, "loss": 0.4}}' >> "{train_dir}/metrics.jsonl"
for _ in $(seq 1 30); do
  [[ "$(wc -l < "{upload_log}" | tr -d ' ')" -ge 2 ]] && break
  sleep 0.2
done
COUNT_AFTER_UPDATE="$(wc -l < "{upload_log}" | tr -d ' ')"
echo "COUNT_AFTER_UPDATE=${{COUNT_AFTER_UPDATE}}"
stop_live_upload_watcher
if kill -0 "${{WPID}}" 2>/dev/null; then
  echo "ORPHAN_ALIVE=1"
  exit 1
fi
echo "ORPHAN_ALIVE=0"
"""
        proc_w = subprocess.run(["bash", "-c", harness], cwd=str(ROOT), capture_output=True, text=True, timeout=20)
        assert proc_w.returncode == 0, f"Watcher harness failed:\nSTDOUT:\n{proc_w.stdout}\nSTDERR:\n{proc_w.stderr}"
        assert "COUNT_AFTER_SKIP=1" in proc_w.stdout, f"Unchanged snapshot was not skipped!\n{proc_w.stdout}"
        assert "COUNT_AFTER_UPDATE=2" in proc_w.stdout, f"Updated metrics did not trigger upload #2!\n{proc_w.stdout}"
        assert "ORPHAN_ALIVE=0" in proc_w.stdout

        records = [json.loads(line) for line in upload_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(records) == 2
        for rec in records:
            assert rec["token"] == "stub_secret_token"
            argv = rec["argv"]
            assert argv[0] == "upload"
            assert "--repo-id" in argv and argv[argv.index("--repo-id") + 1] == "zcy12333/CoDe-OPD-StageA-WebShop"
            assert "--repo-subdir" in argv and argv[argv.index("--repo-subdir") + 1] == "webshop_filler_plasticity_3b_s0"
            assert "--bundle-subdir" in argv and argv[argv.index("--bundle-subdir") + 1] == "live"
            assert "--commit-message" in argv and argv[argv.index("--commit-message") + 1] == "Live sync grpo_opsd_filler records"
            assert "--hf-root" not in argv, "Live sync MUST omit --hf-root to avoid HF checkpoint contention"

        live_bundle = out_root / "webshop_3b_grpo_opsd_filler_s0_live_records.tar.gz"
        assert live_bundle.is_file()
        with tarfile.open(live_bundle, "r:gz") as tf:
            names = set(tf.getnames())
            assert any(n.endswith("metrics.jsonl") for n in names)
            assert any(n.endswith("run.log") for n in names)
        assert (arm_dir / "live_upload.log").is_file()


def test_7_live_upload_ckpts_cpu_merge_single_step_and_dedup():
    """Verify live CPU checkpoint merge & --hf-dir single-step upload skips incomplete ckpts, merges on CPU, uploads once, and leaves 0 orphans/.tmp."""
    launcher = ROOT / "scripts" / "run_webshop_filler_and_plasticity.sh"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        out_base = tmp_path / "out_base"
        out_root = out_base / "qwen2.5-3b-instruct_webshop_s0"
        hf_root = out_root / "hf_checkpoints"
        arm_dir = out_root / "grpo_opsd_filler"
        ckpt30_actor = arm_dir / "checkpoints" / "global_step_30" / "actor"
        ckpt30_actor.mkdir(parents=True)

        # Start with only 1 of 2 rank shards and NO latest_checkpointed_iteration.txt -> must be skipped!
        (ckpt30_actor / "model_world_size_2_rank_0.pt").write_bytes(b"shard0")

        calls_log = tmp_path / "stub_calls.jsonl"
        stub_script = tmp_path / "stub_export_upload.py"
        stub_script.write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            f"log_path = Path({str(calls_log)!r})\n"
            "argv = sys.argv[1:]\n"
            "rec = {'argv': argv, 'cuda_vis': os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>'), 'token': os.environ.get('MODELSCOPE_API_TOKEN', '')}\n"
            "with log_path.open('a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps(rec) + '\\n')\n"
            "if argv and argv[0] == 'merge':\n"
            "    out_dir = Path(argv[argv.index('--out-dir') + 1])\n"
            "    out_dir.mkdir(parents=True, exist_ok=True)\n"
            "    (out_dir / 'config.json').write_text('{\"model_type\": \"qwen2\"}', encoding='utf-8')\n"
            "    (out_dir / 'model.safetensors').write_bytes(b'merged')\n",
            encoding="utf-8",
        )

        harness = f"""
set -euo pipefail
export LIVE_UPLOAD_TEST_ONLY=1
export OUT_ROOT_BASE="{out_base}"
export GPUS=2
export TP=1
export MICRO_BS=4
export MODELSCOPE_TOKEN="stub_ckpt_tok"
export LIVE_UPLOAD=1
export LIVE_UPLOAD_CKPTS=1
export LIVE_UPLOAD_INTERVAL=1
export EXPORT_HF=1
export PYTHON_BIN="{sys.executable}"
export EXPORT_UPLOAD_SCRIPT="{stub_script}"
source "{launcher}"
start_live_upload_watcher "grpo_opsd_filler" "{arm_dir}" "30 60"
WPID="${{LIVE_UPLOAD_PID}}"

# Tick 1: missing latest_checkpointed_iteration.txt AND missing rank_1 -> zero calls
sleep 1.6
CALLS_INCOMPLETE=0
[[ -f "{calls_log}" ]] && CALLS_INCOMPLETE="$(wc -l < "{calls_log}" | tr -d ' ')"
echo "CALLS_INCOMPLETE=${{CALLS_INCOMPLETE}}"

# Add latest_checkpointed_iteration.txt=30, STILL missing rank_1 -> still skipped!
echo "30" > "{arm_dir}/checkpoints/latest_checkpointed_iteration.txt"
sleep 1.4
CALLS_MISSING_SHARD=0
[[ -f "{calls_log}" ]] && CALLS_MISSING_SHARD="$(wc -l < "{calls_log}" | tr -d ' ')"
echo "CALLS_MISSING_SHARD=${{CALLS_MISSING_SHARD}}"

# Now complete rank_1 shard -> watcher must CPU-merge (CUDA_VISIBLE_DEVICES="") + upload --hf-dir ONCE!
printf 'shard1' > "{ckpt30_actor}/model_world_size_2_rank_1.pt"
for _ in $(seq 1 30); do
  [[ -f "{hf_root}/.uploaded_webshop_3b_grpo_opsd_filler_s0_step_30" ]] && break
  sleep 0.2
done

# Sleep across another full interval -> must NOT re-merge or re-upload step 30!
sleep 1.6
CALLS_FINAL="$(wc -l < "{calls_log}" | tr -d ' ')"
echo "CALLS_FINAL=${{CALLS_FINAL}}"

# Create a fake leftover .tmp dir to confirm stop_live_upload_watcher cleans it up
mkdir -p "{hf_root}/stale_interrupted.tmp"
stop_live_upload_watcher
if kill -0 "${{WPID}}" 2>/dev/null; then
  echo "ORPHAN_ALIVE=1"
  exit 1
fi
echo "ORPHAN_ALIVE=0"
"""
        proc = subprocess.run(["bash", "-c", harness], cwd=str(ROOT), capture_output=True, text=True, timeout=25)
        assert proc.returncode == 0, f"Live ckpt harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "CALLS_INCOMPLETE=0" in proc.stdout, f"Merged without latest_checkpointed_iteration.txt!\n{proc.stdout}"
        assert "CALLS_MISSING_SHARD=0" in proc.stdout, f"Merged with missing FSDP rank shard!\n{proc.stdout}"
        assert "CALLS_FINAL=2" in proc.stdout, f"Expected exact 2 calls (1 merge + 1 upload), got:\n{proc.stdout}"
        assert "ORPHAN_ALIVE=0" in proc.stdout

        calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(calls) == 2
        merge_call, upload_call = calls[0], calls[1]
        assert merge_call["argv"][0] == "merge"
        assert merge_call["cuda_vis"] == "", f"Live merge MUST set CUDA_VISIBLE_DEVICES='' (got {merge_call['cuda_vis']!r})"
        assert merge_call["argv"][merge_call["argv"].index("--out-dir") + 1].endswith(".tmp")

        assert upload_call["argv"][0] == "upload"
        assert upload_call["token"] == "stub_ckpt_tok"
        assert "--repo-subdir" in upload_call["argv"]
        assert upload_call["argv"][upload_call["argv"].index("--repo-subdir") + 1] == "webshop_filler_plasticity_3b_s0"
        assert "--hf-dir" in upload_call["argv"]
        assert "--hf-root" not in upload_call["argv"]
        uploaded_dir = Path(upload_call["argv"][upload_call["argv"].index("--hf-dir") + 1])
        assert uploaded_dir == hf_root / "webshop_3b_grpo_opsd_filler_s0_step_30"
        assert (uploaded_dir / "config.json").is_file()
        assert "--commit-message" in upload_call["argv"]
        assert upload_call["argv"][upload_call["argv"].index("--commit-message") + 1] == "Live sync grpo_opsd_filler step 30 HF checkpoint"
        assert (hf_root / ".uploaded_webshop_3b_grpo_opsd_filler_s0_step_30").is_file()
        assert list(hf_root.glob("*.tmp")) == [], "Leftover .tmp directories must be cleaned on watcher stop!"


def test_8_modelscope_isolated_paths_and_unified_hf_exports(monkeypatch):
    """Verify upload_to_modelscope isolates all remote paths under repo_subdir and unifies --hf-dir & --hf-root under hf_exports/."""
    spec = importlib.util.spec_from_file_location("export_hf_and_upload", str(ROOT / "scripts" / "export_hf_and_upload.py"))
    export_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_mod)

    file_uploads: list[dict] = []
    folder_uploads: list[dict] = []

    class _FakeHubApi:
        def login(self, token):
            pass

        def create_model(self, model_id, visibility):
            pass

        def upload_file(self, **kwargs):
            file_uploads.append(kwargs)

        def upload_folder(self, **kwargs):
            folder_uploads.append(kwargs)

    fake_api_mod = types.ModuleType("modelscope.hub.api")
    fake_api_mod.HubApi = _FakeHubApi
    monkeypatch.setitem(sys.modules, "modelscope", types.ModuleType("modelscope"))
    monkeypatch.setitem(sys.modules, "modelscope.hub", types.ModuleType("modelscope.hub"))
    monkeypatch.setitem(sys.modules, "modelscope.hub.api", fake_api_mod)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        live_bundle = tmp_path / "webshop_3b_grpo_opsd_filler_s0_live_records.tar.gz"
        final_bundle = tmp_path / "webshop_3b_grpo_opsd_filler_s0_summary_bundle.tar.gz"
        live_bundle.write_bytes(b"live")
        final_bundle.write_bytes(b"final")

        hf_root = tmp_path / "hf_checkpoints"
        ckpt30 = hf_root / "webshop_3b_grpo_opsd_filler_s0_step_30"
        ckpt60 = hf_root / "webshop_3b_grpo_opsd_filler_s0_step_60"
        ckpt30.mkdir(parents=True)
        ckpt60.mkdir(parents=True)
        (ckpt30 / "config.json").write_text("{}")
        (ckpt60 / "config.json").write_text("{}")

        repo_id = "zcy12333/CoDe-OPD-StageA-WebShop"
        sub = "webshop_filler_plasticity_3b_s0"

        # 1. Live records upload -> .../live/<live_bundle>
        export_mod.upload_to_modelscope(
            repo_id=repo_id,
            token="tok",
            bundle_path=live_bundle,
            repo_subdir=sub,
            bundle_subdir="live",
            commit_message="Live sync grpo_opsd_filler records",
        )
        # 2. Live single-step HF upload -> .../hf_exports/<ckpt30>
        export_mod.upload_to_modelscope(
            repo_id=repo_id,
            token="tok",
            hf_dir=ckpt30,
            repo_subdir=sub,
            commit_message="Live sync grpo_opsd_filler step 30 HF checkpoint",
        )
        # 3. Post-arm final upload -> .../bundles/<final_bundle> + .../hf_exports/<ckpt60> (skips ckpt30 via shared repo_tag!)
        export_mod.upload_to_modelscope(
            repo_id=repo_id,
            token="tok",
            bundle_path=final_bundle,
            hf_root=hf_root,
            repo_subdir=sub,
            bundle_subdir="bundles",
        )

    assert [u["path_in_repo"] for u in file_uploads] == [
        f"{sub}/live/{live_bundle.name}",
        f"{sub}/bundles/{final_bundle.name}",
    ]
    assert [u["path_in_repo"] for u in folder_uploads] == [
        f"{sub}/hf_exports/{ckpt30.name}",
        f"{sub}/hf_exports/{ckpt60.name}",
    ]


def test_9_preflight_disk_guard_eager_arm2_and_setup_webshop_python_bin():
    """Verify setup_webshop.sh PYTHON_BIN compat, 230 GiB disk guard, and eager Arm 2 checkpoint preflight."""
    setup_sh = ROOT / "scripts" / "setup_webshop.sh"
    launcher = ROOT / "scripts" / "run_webshop_filler_and_plasticity.sh"

    # (a) scripts/setup_webshop.sh passes bash -n, avoids hardcoded `exec python `, and honors PYTHON_BIN
    assert subprocess.run(["bash", "-n", str(setup_sh)], check=False).returncode == 0
    setup_text = setup_sh.read_text(encoding="utf-8")
    assert "exec python " not in setup_text
    assert 'PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"' in setup_text

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fake_py = tmp_path / "fake_python.sh"
        fake_py.write_text("#!/usr/bin/env bash\necho \"FAKE_PY_ARGS:$*\"\n", encoding="utf-8")
        fake_py.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME")}
        env["PYTHON_BIN"] = str(fake_py)
        proc_sw = subprocess.run(
            ["bash", str(setup_sh), "--directory", "/tmp/ws_test"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_sw.returncode == 0, proc_sw.stderr
        assert "FAKE_PY_ARGS:-m cord.setup_webshop --directory /tmp/ws_test" in proc_sw.stdout

        # (b) Launcher disk preflight hard-aborts at REQ_GIB=230 (not 160) & forwards PYTHON_BIN to setup_webshop.sh
        launcher_text = launcher.read_text(encoding="utf-8")
        assert "REQ_GIB=230" in launcher_text
        assert 'if [[ "${FREE_GIB}" -lt "${REQ_GIB}" ]]; then' in launcher_text
        assert 'if [[ "${FREE_GIB}" -lt 160 ]]' not in launcher_text
        assert 'PYTHON_BIN="${PYTHON_BIN}" bash scripts/setup_webshop.sh --directory "${WEBSHOP_DATA}"' in launcher_text
        assert 'if [[ " ${ARMS} " == *" arm2_s60_to_grpo "* ]]; then' in launcher_text
        assert 'ARM2_S60_MODEL_PATH="$(resolve_arm2_model_path)"' in launcher_text

        # (c) Verify resolve_arm2_model_path invokes download-ckpt when DRY_RUN=0, and makes 0 calls when DRY_RUN=1
        call_log = tmp_path / "arm2_calls.jsonl"
        stub_dl = tmp_path / "stub_dl.py"
        stub_dl.write_text(
            "import json, sys\n"
            f"with open({str(call_log)!r}, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "print('/tmp/verified_arm2_s60_ckpt')\n",
            encoding="utf-8",
        )
        # Bare DRY_RUN=1 must NEVER invoke stub_dl (zero network calls)
        dry_env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL")}
        dry_env["DRY_RUN"] = "1"
        dry_env["PYTHON_BIN"] = sys.executable
        dry_env["EXPORT_UPLOAD_SCRIPT"] = str(stub_dl)
        proc_dry = subprocess.run(["bash", str(launcher)], cwd=str(ROOT), env=dry_env, capture_output=True, text=True)
        assert proc_dry.returncode == 0, proc_dry.stderr
        assert not call_log.exists(), "DRY_RUN=1 must not invoke download-ckpt / verify-ckpt!"

        # Live resolve_arm2_model_path (DRY_RUN=0) MUST invoke download-ckpt with exact ModelScope repo & subpath
        harness = f"""
set -euo pipefail
export LIVE_UPLOAD_TEST_ONLY=1
export DRY_RUN=0
export OUT_ROOT_BASE="{tmp_path / 'out'}"
export MODELSCOPE_CACHE="{tmp_path / 'ms_cache'}"
export PYTHON_BIN="{sys.executable}"
export EXPORT_UPLOAD_SCRIPT="{stub_dl}"
source "{launcher}"
if [[ " ${{ARMS}} " == *" arm2_s60_to_grpo "* ]]; then
  ARM2_S60_MODEL_PATH="$(resolve_arm2_model_path)"
  export ARM2_S60_MODEL_PATH
fi
echo "RESOLVED=${{ARM2_S60_MODEL_PATH}}"
"""
        proc_live = subprocess.run(["bash", "-c", harness], cwd=str(ROOT), capture_output=True, text=True)
        assert proc_live.returncode == 0, proc_live.stderr
        assert "RESOLVED=/tmp/verified_arm2_s60_ckpt" in proc_live.stdout
        calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(calls) == 1
        assert calls[0][0] == "download-ckpt"
        assert calls[0][calls[0].index("--repo-id") + 1] == "zcy12333/CoDe-OPD-StageA-SearchQA-A800"
        assert (
            calls[0][calls[0].index("--subpath") + 1]
            == "webshop_cov_opsd_3b_s0_09e3e55/hf_exports/webshop_cov_opsd_3b_skillsd_base_step60"
        )
