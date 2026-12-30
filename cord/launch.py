"""Run the fixed CORD recipes with practical resource controls."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import uuid

from .recipes import METHOD_SPECS, METHODS, MODEL, PROJECTION_MODES, TASKS

ROOT = Path(__file__).resolve().parents[1]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "evaluate"))
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument(
        "--projection",
        choices=PROJECTION_MODES,
        default=None,
        help="Optional override for projection mode (" + ", ".join(PROJECTION_MODES) + ").",
    )
    p.add_argument(
        "--teacher-skill-mode",
        choices=("matched", "shuffled", "filler"),
        default=None,
        help="Optional override for SkillProvider routing (matched, shuffled derangement, or length-matched neutral filler).",
    )
    p.add_argument("--code-eps", type=float, default=1e-8, help="Numerical stability epsilon for CoDe projection.")
    p.add_argument(
        "--code-h-norm2-min",
        type=float,
        default=1e-12,
        help="Minimum ||h_t||^2 threshold below which per-token entropy projection is safely skipped.",
    )
    p.add_argument("--code-causal-rho-tok", type=float, default=0.99, help="Within-turn discount for Causal-Group CoDe.")
    p.add_argument("--code-causal-rho-turn", type=float, default=0.9, help="Cross-turn discount for Causal-Group CoDe.")
    p.add_argument("--code-causal-adv-scale", type=float, default=0.5, help="Scale factor for standardized causal entropy adv.")
    p.add_argument("--code-causal-adv-clip", type=float, default=2.0, help="Clip bound for causal entropy adv.")
    p.add_argument("--entropy-coeff", type=float, default=None, help="Optional static entropy bonus coefficient.")
    p.add_argument("--pg-loss-coef", type=float, default=None, help="Override GRPO policy gradient loss weight (0.0 for Pure OPSD).")
    p.add_argument(
        "--cov-opsd-mode",
        choices=("adaptive", "partial", "fixed"),
        default=None,
        help="Conditional OPSD centering mode (adaptive, partial, or fixed).",
    )
    p.add_argument("--cov-opsd-tau", type=float, default=None, help="Conditional OPSD temperature calibration tau (default: 2.5).")
    p.add_argument("--cov-opsd-partial-beta", type=float, default=None, help="Conditional OPSD partial centering beta (alpha = 1 - beta).")
    p.add_argument("--cov-opsd-rl-eps", type=float, default=None, help="Zero-variance RL fallback threshold on ||r_k||_2.")
    p.add_argument("--cov-opsd-dec-coef", type=float, default=None, help="Weight on conditional OPSD decision-token loss.")
    p.add_argument("--cov-opsd-other-coef", type=float, default=None, help="Weight on non-decision-token OPSD loss.")
    p.add_argument("--cov-opsd-top-k", type=int, default=None, help="Compact candidate vocab size K per decision position.")
    p.add_argument("--cov-opsd-max-dec", type=int, default=None, help="Max decision positions tracked per trajectory row.")
    p.add_argument(
        "--cov-opsd-task-type",
        choices=("auto", "webshop", "alfworld", "search"),
        default=None,
        help="Decision mask parser task type (default: auto).",
    )
    p.add_argument("--seed", type=int, default=0, help="Random seed for data sampling and environment resets.")
    p.add_argument("--lr", type=float, default=1e-6, help="Actor optimizer learning rate (default: 1e-6).")
    p.add_argument("--kl-loss-coef", type=float, default=0.01, help="Reference KL regularization coefficient (default: 0.01).")
    p.add_argument("--max-prompt-length", type=int, default=None, help="Override max prompt token length (default: task recipe).")
    p.add_argument("--max-response-length", type=int, default=512, help="Override max response token length (default: 512).")
    p.add_argument("--skills-dir", type=Path, default=None, help="Optional custom skill bank directory (default: skills/<task>).")
    p.add_argument("--rsi-evolve-freq", type=int, default=30, help="EP-RSI outer-loop skill evolution interval (steps).")
    p.add_argument("--rsi-summarizer-api-base", default="", help="OpenAI-compatible local vLLM base URL for EP-RSI summarizer.")
    p.add_argument("--rsi-summarizer-model", default="Qwen/Qwen2.5-32B-Instruct", help="Model name for EP-RSI summarizer.")
    p.add_argument("--rsi-naive", action="store_true", help="Force naive RSI ablation mode (no novelty ranking / admission gate).")
    p.add_argument("--model", default=MODEL, help="Model identifier or local model directory.")
    p.add_argument("--nnodes", type=int, default=1, help="Number of training nodes (default: 1).")
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--tensor-parallel", type=int, default=2)
    p.add_argument("--micro-batch-size", type=int, default=4, help="Memory control for actor forward/backward.")
    p.add_argument("--logprob-micro-batch-size", type=int, default=4, help="Memory control for scoring.")
    p.add_argument("--steps", type=int, default=150, help="Total training steps (default: 150).")
    p.add_argument("--save-freq", type=int, default=None, help="Checkpoint save interval (default: --steps).")
    p.add_argument("--test-freq", type=int, default=5, help="Validation interval in steps (default: 5).")
    p.add_argument("--train-batch-size", type=int, default=16, help="Prompts per training step (default: 16).")
    p.add_argument("--val-batch-size", type=int, default=None, help="Validation prompts (default: 128 train / task final_size eval).")
    p.add_argument("--mini-batch-size", type=int, default=None, help="PPO mini-batch size (default: task recipe).")
    p.add_argument("--max-steps", type=int, default=None, help="Max environment interaction turns (default: task recipe).")
    p.add_argument("--rollout-n", type=int, default=8, help="GRPO group size per prompt (default: 8).")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.6, help="vLLM GPU memory utilization (default: 0.6).")
    p.add_argument("--max-model-len", type=int, default=None, help="Optional vLLM max_model_len / max_num_batched_tokens cap.")
    p.add_argument("--param-offload", action="store_true", help="Enable FSDP actor parameter offload.")
    p.add_argument("--optimizer-offload", action="store_true", help="Enable FSDP actor optimizer offload.")
    p.add_argument("--enforce-eager", action="store_true", help="Disable vLLM CUDA graph capture (faster startup for smoke tests).")
    p.add_argument("--no-val-before-train", action="store_true", help="Skip step-0 validation (useful for quick smoke tests).")
    p.add_argument("--logger", default="console", help="Comma-separated verl logger backends (e.g. console or console,wandb).")
    p.add_argument("--project-name", default="code-opd-stage-a", help="Experiment tracking project name.")
    p.add_argument("--experiment-name", default=None, help="Experiment run name.")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--checkpoint", type=Path, help="Evaluation checkpoint directory global_step_N.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved Hydra command and config without executing or writing files.")
    return p


def _override(key, value):
    if isinstance(value, bool):
        value = str(value).lower()
    elif isinstance(value, str):
        value = json.dumps(value)
    return f"{key}={value}"


def plan(args, run_dir):
    cfg = TASKS[args.task]
    spec = METHOD_SPECS[args.method]
    recipe = spec["recipe"]
    projection_mode = args.projection or spec["projection_mode"]
    teacher_skill_mode = args.teacher_skill_mode or spec.get("teacher_skill_mode", "matched")
    entropy_coeff = args.entropy_coeff if args.entropy_coeff is not None else spec.get("entropy_coeff", None)
    pg_loss_coef = args.pg_loss_coef if args.pg_loss_coef is not None else float(spec.get("pg_loss_coef", 1.0))
    cov_opsd_mode = args.cov_opsd_mode or spec.get("cov_opsd_mode", "adaptive")
    cov_opsd_tau = args.cov_opsd_tau if args.cov_opsd_tau is not None else float(spec.get("cov_opsd_tau", 2.5))
    cov_opsd_partial_beta = (
        args.cov_opsd_partial_beta
        if args.cov_opsd_partial_beta is not None
        else float(spec.get("cov_opsd_partial_beta", 0.5))
    )
    cov_opsd_rl_eps = args.cov_opsd_rl_eps if args.cov_opsd_rl_eps is not None else float(spec.get("cov_opsd_rl_eps", 1e-6))
    cov_opsd_dec_coef = (
        args.cov_opsd_dec_coef if args.cov_opsd_dec_coef is not None else float(spec.get("cov_opsd_dec_coef", 0.05))
    )
    cov_opsd_other_coef = (
        args.cov_opsd_other_coef
        if args.cov_opsd_other_coef is not None
        else float(spec.get("cov_opsd_other_coef", 0.001))
    )
    cov_opsd_top_k = args.cov_opsd_top_k if args.cov_opsd_top_k is not None else int(spec.get("cov_opsd_top_k", 64))
    cov_opsd_max_dec = args.cov_opsd_max_dec if args.cov_opsd_max_dec is not None else int(spec.get("cov_opsd_max_dec", 8))
    cov_opsd_task_type = args.cov_opsd_task_type or spec.get("cov_opsd_task_type", "auto")
    training = args.mode == "train"
    rsi_enabled = bool(spec.get("rsi_enabled", False)) and training
    rsi_naive = bool(args.rsi_naive or spec.get("rsi_naive", False))
    steps = args.steps
    save_freq = args.save_freq if args.save_freq is not None else steps
    train_size = args.train_batch_size
    val_size = args.val_batch_size if args.val_batch_size is not None else (128 if training else cfg["final_size"])
    mini_batch = args.mini_batch_size if args.mini_batch_size is not None else cfg["mini_batch"]
    max_steps = args.max_steps if args.max_steps is not None else cfg["max_steps"]
    prompt_tokens = args.max_prompt_length if args.max_prompt_length is not None else cfg["prompt_tokens"]
    response_tokens = args.max_response_length
    skills_dir = args.skills_dir.expanduser().resolve() if args.skills_dir is not None else (ROOT / "skills" / args.task)
    logger_backends = [item.strip() for item in args.logger.split(",") if item.strip()]
    logger_override = "trainer.logger=[" + ",".join(logger_backends) + "]"
    exp_name = args.experiment_name or f"{args.task}-{args.method}"
    manifest = ROOT / "manifests" / cfg["validation" if training else "test"]
    if not manifest.is_file():
        raise ValueError(f"Missing bundled manifest: {manifest.name}")
    entries = json.loads(manifest.read_text())
    if len(entries) < val_size:
        raise ValueError(f"Manifest has {len(entries)} entries; {val_size} required.")
    if args.task == "webshop":
        if not all(isinstance(i, int) and 0 <= i < 500 for i in entries):
            raise ValueError("WebShop manifest must contain test goal IDs 0 through 499.")
    elif any(Path(i).is_absolute() or ".." in Path(i).parts for i in entries):
        raise ValueError("ALFWorld manifest must contain relative dataset paths.")
    checkpoint = args.checkpoint or args.output_dir / "checkpoints" / f"global_step_{steps}"
    values = {
        "algorithm.adv_estimator": "grpo",
        "algorithm.use_kl_in_reward": False,
        "+algorithm.cord.recipe": recipe,
        "+algorithm.cord.projection_mode": projection_mode,
        "+algorithm.cord.code_eps": args.code_eps,
        "+algorithm.cord.h_norm2_min": args.code_h_norm2_min,
        "+algorithm.cord.code_causal_rho_tok": args.code_causal_rho_tok,
        "+algorithm.cord.code_causal_rho_turn": args.code_causal_rho_turn,
        "+algorithm.cord.code_causal_adv_scale": args.code_causal_adv_scale,
        "+algorithm.cord.code_causal_adv_clip": args.code_causal_adv_clip,
        "+algorithm.cord.skills_dir": str(skills_dir),
        "+algorithm.cord.teacher_skill_mode": teacher_skill_mode,
        "+algorithm.rsi.enabled": rsi_enabled,
        "+algorithm.rsi.naive_mode": rsi_naive,
        "+algorithm.rsi.evolve_freq": args.rsi_evolve_freq,
        "+algorithm.rsi.summarizer_api_base": args.rsi_summarizer_api_base,
        "+algorithm.rsi.summarizer_model": args.rsi_summarizer_model,
        "+algorithm.rsi.snapshot_dir": str(run_dir / "rsi_skills"),
        "data.train_files": str(run_dir / "data/train.parquet"),
        "data.val_files": str(run_dir / "data/test.parquet"),
        "data.train_batch_size": train_size,
        "data.val_batch_size": val_size,
        "data.max_prompt_length": prompt_tokens,
        "data.max_response_length": response_tokens,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        "data.return_raw_chat": True,
        "+data.seed": args.seed,
        "actor_rollout_ref.model.path": args.model,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.optim.lr": args.lr,
        "actor_rollout_ref.actor.checkpoint.contents": ["model", "extra"],
        "actor_rollout_ref.actor.ppo_mini_batch_size": mini_batch,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": args.micro_batch_size,
        "actor_rollout_ref.actor.use_kl_loss": True,
        "actor_rollout_ref.actor.kl_loss_coef": args.kl_loss_coef,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
        "actor_rollout_ref.actor.pg_loss_coef": pg_loss_coef,
        "actor_rollout_ref.actor.cov_opsd_mode": cov_opsd_mode,
        "actor_rollout_ref.actor.cov_opsd_tau": cov_opsd_tau,
        "actor_rollout_ref.actor.cov_opsd_partial_beta": cov_opsd_partial_beta,
        "actor_rollout_ref.actor.cov_opsd_rl_eps": cov_opsd_rl_eps,
        "actor_rollout_ref.actor.cov_opsd_dec_coef": cov_opsd_dec_coef,
        "actor_rollout_ref.actor.cov_opsd_other_coef": cov_opsd_other_coef,
        "actor_rollout_ref.actor.cov_opsd_top_k": cov_opsd_top_k,
        "actor_rollout_ref.actor.cov_opsd_max_dec": cov_opsd_max_dec,
        "actor_rollout_ref.actor.cov_opsd_task_type": cov_opsd_task_type,
        "actor_rollout_ref.actor.fsdp_config.param_offload": args.param_offload,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": args.optimizer_offload,
        "actor_rollout_ref.actor.use_invalid_action_penalty": True,
        "actor_rollout_ref.actor.invalid_action_penalty_coef": 0.1,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": args.logprob_micro_batch_size,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": args.tensor_parallel,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.gpu_memory_utilization": args.gpu_memory_utilization,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.enforce_eager": args.enforce_eager,
        "actor_rollout_ref.rollout.free_cache_engine": False,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 0.0 if training else 0.4,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": not training,
        "actor_rollout_ref.rollout.val_kwargs.top_p": 1.0,
        "actor_rollout_ref.rollout.val_kwargs.top_k": -1,
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": args.logprob_micro_batch_size,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "env.env_name": cfg["env"],
        "env.seed": args.seed,
        "env.max_steps": max_steps,
        "env.history_length": 2,
        "env.rollout.n": args.rollout_n,
        "env.resources_per_worker.num_cpus": 0.1,
        f"+env.{args.task}.fixed_val": True,
        f"+env.{args.task}." + ("eval_manifest" if args.task == "alfworld" else "val_goal_manifest"): str(manifest),
        "trainer.critic_warmup": 0,
        "trainer.logger": logger_override,
        "trainer.project_name": args.project_name,
        "trainer.experiment_name": exp_name,
        "trainer.n_gpus_per_node": args.gpus,
        "trainer.nnodes": args.nnodes,
        "trainer.ray_wait_register_center_timeout": 600,
        "trainer.save_freq": save_freq if training else -1,
        "trainer.resume_mode": "disable" if training else "resume_path",
        "trainer.default_local_dir": str(args.output_dir / "checkpoints"),
        "trainer.val_only": not training,
        "trainer.val_repeat_n": 1 if training else 4,
        "trainer.test_freq": args.test_freq if training else -1,
        "trainer.total_epochs": steps,
        "trainer.val_before_train": (not args.no_val_before_train) if training else True,
        "+trainer.evaluation_output_dir": str(run_dir / "evaluation"),
        "+trainer.save_val_traces": True,
        "hydra.run.dir": str(run_dir / "hydra"),
        "hydra.job.chdir": False,
    }
    if entropy_coeff is not None:
        values["actor_rollout_ref.actor.entropy_coeff"] = entropy_coeff
    if args.max_model_len is not None:
        values["actor_rollout_ref.rollout.max_model_len"] = args.max_model_len
        values["actor_rollout_ref.rollout.max_num_batched_tokens"] = args.max_model_len
    if args.task == "webshop":
        values["env.webshop.use_small"] = True
        values["env.webshop.human_goals"] = False
    if not training:
        values["trainer.resume_from_path"] = str(checkpoint)
    cmd = [sys.executable, "-m", "verl.trainer.main_cord"]
    cmd += [_override(k, v) for k, v in values.items() if k != "trainer.logger"]
    cmd.append(logger_override)
    return cmd, entries[:val_size], train_size, val_size, checkpoint, values


def storage_budget_gib(args):
    """Bound the released 3B recipe; scale proportionally for 7B+ models."""
    model = Path(args.model).expanduser()
    local = model.is_dir()
    model_lower = str(args.model).lower()
    small_model = args.model == MODEL or any(tag in model_lower for tag in ("0.5b", "1.5b", "3b"))
    if local:
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = model / name
            if index.is_file():
                size = json.loads(index.read_text()).get("metadata", {}).get("total_size", 0)
                small_model = 0 < size <= 7 * 1024 ** 3
                break
        else:
            weights = model / "model.safetensors"
            if weights.is_file():
                small_model = 0 < weights.stat().st_size <= 7 * 1024 ** 3
    save_freq = args.save_freq if args.save_freq is not None else args.steps
    num_ckpts = (args.steps // save_freq) + (1 if args.steps % save_freq else 0) if save_freq > 0 else 1
    if not small_model:
        if args.mode == "evaluate":
            return 16 if local else 32
        # Each 7B FSDP actor checkpoint is ~28-30 GiB (fp32 master weights) plus HF/runtime cache.
        return max(120, 40 + 40 * num_ckpts)
    if args.mode == "evaluate":
        return 8 if local else 16
    # Each 3B FSDP actor checkpoint is ~13 GiB (fp32 master weights) plus HF/runtime cache.
    return max(64, 24 + 20 * num_ckpts)


def validate_assets(args, entries):
    if args.task == "alfworld":
        data = Path(os.environ.get("ALFWORLD_DATA", str(ROOT / "data/alfworld"))).expanduser()
        required = [data / p for p in entries]
        required += [data / "logic/alfred.pddl", data / "logic/alfred.twl2", data / "json_2.1.1/train"]
        os.environ["ALFWORLD_DATA"] = str(data.resolve())
    else:
        data = Path(os.environ.get("WEBSHOP_DATA", str(ROOT / "data/webshop"))).expanduser()
        index = Path(os.environ.get("WEBSHOP_INDEX", str(ROOT / "data/webshop/indexes"))).expanduser()
        required = [data / name for name in ("items_shuffle_1000.json", "items_ins_v2_1000.json", "items_human_ins.json")]
        required.append(index)
        os.environ["WEBSHOP_DATA"] = str(data.resolve())
        os.environ["WEBSHOP_INDEX"] = str(index.resolve())
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise ValueError("Benchmark assets are missing; follow README setup instructions: " + ", ".join(missing[:3]))


def _runtime_dirs(output):
    temporary = ROOT / "t" / hashlib.sha256(str(output).encode()).hexdigest()[:8]
    env_ray_tmp = os.environ.get("RAY_TMPDIR", "").strip()
    # Keep RAY_TMPDIR unresolved (e.g. /tmp/r -> /workspace/data/cache/ray) so Ray AF_UNIX
    # socket paths stay well below the Linux 107-byte sun_path limit.
    ray_tmpdir = Path(env_ray_tmp).expanduser() if env_ray_tmp else (ROOT / "r")
    return temporary, ray_tmpdir


def runtime_env(output, run_dir=None):
    env = os.environ.copy()
    runtime = output / ".runtime"
    temporary, ray_tmpdir = _runtime_dirs(output)
    # Respect caller-provided HF_HOME / cache paths so multi-arm runs share one
    # local HuggingFace download cache instead of re-downloading per arm.
    hf_home = Path(env["HF_HOME"]).expanduser() if env.get("HF_HOME", "").strip() else (runtime / "huggingface")
    hf_hub = Path(env["HF_HUB_CACHE"]).expanduser() if env.get("HF_HUB_CACHE", "").strip() else (hf_home / "hub")
    hf_datasets = (
        Path(env["HF_DATASETS_CACHE"]).expanduser()
        if env.get("HF_DATASETS_CACHE", "").strip()
        else (hf_home / "datasets")
    )
    transformers_cache = (
        Path(env["TRANSFORMERS_CACHE"]).expanduser() if env.get("TRANSFORMERS_CACHE", "").strip() else hf_hub
    )
    paths = {
        "HF_HOME": hf_home,
        "HF_HUB_CACHE": hf_hub,
        "HF_DATASETS_CACHE": hf_datasets,
        "TRANSFORMERS_CACHE": transformers_cache,
        "XDG_CACHE_HOME": runtime / "cache",
        "TORCH_HOME": runtime / "torch",
        "TORCHINDUCTOR_CACHE_DIR": runtime / "torchinductor",
        "TRITON_CACHE_DIR": runtime / "triton",
        "VLLM_CACHE_ROOT": runtime / "vllm",
        "TMPDIR": temporary,
        "TEMP": temporary,
        "TMP": temporary,
        "RAY_TMPDIR": ray_tmpdir,
    }
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HYDRA_FULL_ERROR"] = "1"
    env["RAY_USAGE_STATS_ENABLED"] = "0"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["VLLM_DO_NOT_TRACK"] = "1"
    # Legacy vLLM 0.8.x/0.9.x requires V0 + FLASH_ATTN inside verl 0.3.1;
    # vLLM >= 0.10.0 (e.g. requirements.txt vllm==0.11.0) uses its native V1 backend.
    try:
        import importlib.metadata

        vllm_ver = tuple(int(x) for x in importlib.metadata.version("vllm").split(".")[:2])
        if vllm_ver < (0, 10):
            env.setdefault("VLLM_USE_V1", "0")
            env.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
    except Exception:
        pass
    env["TOKENIZERS_PARALLELISM"] = "false"
    if run_dir is not None:
        env["CODE_OPD_METRICS_JSONL"] = str(run_dir / "metrics.jsonl")
    return env


def execute(cmd, env, output, run_dir, budget):
    from .storage import RESERVE, tree_bytes
    import shutil

    log_limit = 32 * 1024 * 1024
    stop = threading.Event()
    violation = []
    with (run_dir / "run.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                start_new_session=True)

        def monitor():
            while not stop.wait(10):
                try:
                    free_bytes = shutil.disk_usage(output).free
                    used_bytes = sum(tree_bytes(Path(p)) for p in budget["tracked_roots"])
                except OSError:
                    # Tolerate transient NAS/NFS stat hiccups without killing the monitor thread.
                    continue
                if free_bytes < RESERVE:
                    violation.append("Free space dropped below the 64 GiB reserve.")
                elif used_bytes > budget["maximum_retained_bytes"]:
                    violation.append("Run output exceeded its registered storage budget.")
                if violation:
                    os.killpg(proc.pid, signal.SIGTERM)
                    return

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        written = 0
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if written < log_limit:
                    text = line[:log_limit - written]
                    log.write(text)
                    log.flush()
                    written += len(text.encode("utf-8"))
            result = proc.wait()
        except KeyboardInterrupt:
            os.killpg(proc.pid, signal.SIGTERM)
            result = proc.wait()
        finally:
            stop.set()
            watcher.join(timeout=2)
    if violation:
        (run_dir / "storage-stop.json").write_text(json.dumps(violation) + "\n")
        raise RuntimeError(violation[0])
    if result:
        raise RuntimeError(f"Run exited with status {result}; see {run_dir / 'run.log'}.")


def main():
    p = parser()
    args = p.parse_args()
    if min(args.nnodes, args.gpus, args.tensor_parallel, args.micro_batch_size, args.logprob_micro_batch_size) < 1:
        p.error("Node, GPU, tensor-parallel and micro-batch counts must be positive.")
    if args.gpus % args.tensor_parallel:
        p.error("--gpus must be divisible by --tensor-parallel.")
    minibatch = args.mini_batch_size if args.mini_batch_size is not None else TASKS[args.task]["mini_batch"]
    world_size = args.nnodes * args.gpus
    if minibatch % (world_size * args.micro_batch_size):
        p.error("PPO mini-batch must divide evenly across total GPUs (nnodes * gpus) and actor micro-batches.")
    if args.checkpoint and args.mode != "evaluate":
        p.error("--checkpoint is for evaluation.")
    args.output_dir = (args.output_dir or ROOT / "outputs" /
                       f"{args.task}-{args.method}").expanduser().resolve()
    if args.checkpoint:
        args.checkpoint = args.checkpoint.expanduser().resolve()
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = args.output_dir / "runs" / f"{args.mode}-{suffix}"
    cmd, entries, train_size, val_size, checkpoint, values = plan(args, run_dir)
    if args.dry_run:
        summary = {
            "dry_run": True,
            "mode": args.mode,
            "task": args.task,
            "method": args.method,
            "model": args.model,
            "output_dir": str(args.output_dir),
            "storage_budget_gib": storage_budget_gib(args),
            "key_overrides": {
                k: values[k]
                for k in (
                    "+algorithm.cord.recipe",
                    "+algorithm.cord.projection_mode",
                    "+algorithm.cord.teacher_skill_mode",
                    "+algorithm.cord.skills_dir",
                    "+algorithm.rsi.enabled",
                    "actor_rollout_ref.model.path",
                    "actor_rollout_ref.actor.pg_loss_coef",
                    "actor_rollout_ref.actor.optim.lr",
                    "actor_rollout_ref.actor.kl_loss_coef",
                    "actor_rollout_ref.actor.kl_loss_type",
                    "actor_rollout_ref.actor.invalid_action_penalty_coef",
                    "actor_rollout_ref.actor.ppo_mini_batch_size",
                    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
                    "actor_rollout_ref.actor.fsdp_config.param_offload",
                    "actor_rollout_ref.actor.fsdp_config.optimizer_offload",
                    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
                    "actor_rollout_ref.rollout.tensor_model_parallel_size",
                    "actor_rollout_ref.rollout.gpu_memory_utilization",
                    "data.train_batch_size",
                    "data.val_batch_size",
                    "data.max_prompt_length",
                    "data.max_response_length",
                    "+data.seed",
                    "env.env_name",
                    "env.max_steps",
                    "env.history_length",
                    "env.rollout.n",
                    "trainer.nnodes",
                    "trainer.n_gpus_per_node",
                    "trainer.resume_mode",
                    "trainer.total_epochs",
                    "trainer.save_freq",
                    "trainer.test_freq",
                    "trainer.val_repeat_n",
                    "+trainer.save_val_traces",
                )
                if k in values
            },
            "command": shlex.join(cmd),
        }
        print(json.dumps(summary, indent=2))
        return
    if args.mode == "train":
        ckpt_root = args.output_dir / "checkpoints"
        if ckpt_root.exists() and any(ckpt_root.iterdir()):
            p.error("Checkpoint output already exists; choose a new --output-dir. Existing files are retained.")
    elif not (checkpoint / "actor").is_dir():
        p.error(f"Missing checkpoint actor directory: {checkpoint / 'actor'}")
    else:
        expected = [checkpoint / "actor" / f"model_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)]
        if any(not path.is_file() for path in expected):
            p.error("Checkpoint model shards are incomplete or were saved with a different GPU count.")
    validate_assets(args, entries)
    run_dir.mkdir(parents=True, exist_ok=False)
    from .storage import preflight
    temporary, ray_tmpdir = _runtime_dirs(args.output_dir)
    budget = preflight(args.output_dir, run_dir, args.mode == "train",
                       (temporary, ray_tmpdir), additional_gib=storage_budget_gib(args))
    (run_dir / "config.json").write_text(json.dumps(values, indent=2) + "\n")
    (run_dir / "command.txt").write_text(shlex.join(cmd) + "\n")
    import importlib.metadata
    versions = {}
    for name in ("torch", "vllm", "ray", "transformers", "tensordict", "flash-attn", "alfworld"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    sources = {}
    for folder in ("cord", "verl", "agent_system", "skills", "manifests"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and not path.is_symlink() and path.stat().st_size <= 2 * 1024 * 1024 and path.suffix in (".py", ".yaml", ".json", ".md"):
                sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (run_dir / "provenance.json").write_text(json.dumps({"python": sys.version, "packages": versions,
                  "source_sha256": sources}, indent=2) + "\n")
    from .prepare import prepare
    prepare(run_dir / "data", train_size, val_size)
    env = runtime_env(args.output_dir, run_dir=run_dir)
    execute(cmd, env, args.output_dir, run_dir, budget)
    print(f"Completed. Run records: {run_dir}")


if __name__ == "__main__":
    main()
