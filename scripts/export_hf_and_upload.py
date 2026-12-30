#!/usr/bin/env python3
"""Merge verl FSDP sharded actor checkpoints into standard HuggingFace bf16 safetensors
and optionally upload deliverables (summary bundle + HF checkpoints) to ModelScope.

Never hardcode API tokens in code; pass MODELSCOPE_API_TOKEN via environment variable.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

DEFAULT_MODELSCOPE_REPO = "zcy12333/CoDe-OPD-StageA-WebShop"
DEFAULT_ARM2_S60_REPO = "zcy12333/CoDe-OPD-StageA-SearchQA-A800"
DEFAULT_ARM2_S60_SUBPATH = "webshop_cov_opsd_3b_s0_09e3e55/hf_exports/webshop_cov_opsd_3b_skillsd_base_step60"

import torch
from transformers import AutoConfig, AutoModelForCausalLM

TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def _detect_world_size(actor_dir: Path) -> int:
    pattern = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")
    world_sizes = set()
    ranks = set()
    for p in actor_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            world_sizes.add(int(m.group(1)))
            ranks.add(int(m.group(2)))
    if len(world_sizes) != 1:
        raise ValueError(f"Expected exactly 1 world_size in {actor_dir}, found {sorted(world_sizes)}")
    ws = next(iter(world_sizes))
    expected = set(range(ws))
    if ranks != expected:
        raise ValueError(f"Incomplete shards in {actor_dir}: missing ranks {sorted(expected - ranks)}")
    return ws


def merge_fsdp_to_hf(actor_dir: Path, out_dir: Path, dtype: torch.dtype = torch.bfloat16) -> Path:
    """Merge model_world_size_{W}_rank_{0..W-1}.pt DTensor shards into a standard HF directory."""
    if not actor_dir.is_dir():
        raise FileNotFoundError(f"Actor checkpoint directory not found: {actor_dir}")
    ws = _detect_world_size(actor_dir)
    print(f"[merge] Loading {ws} FSDP shards from {actor_dir} ...")

    shards = [
        torch.load(actor_dir / f"model_world_size_{ws}_rank_{r}.pt", map_location="cpu", weights_only=False)
        for r in range(ws)
    ]

    merged_sd = {}
    keys = list(shards[0].keys())
    for k in keys:
        v0 = shards[0][k]
        if hasattr(v0, "placements") and hasattr(v0, "_local_tensor"):
            placements = v0.placements
            shard_dims = [p.dim for p in placements if hasattr(p, "dim")]
            if len(shard_dims) == 1:
                dim = shard_dims[0]
                tensor = torch.cat([s[k]._local_tensor for s in shards], dim=dim)
            elif len(shard_dims) == 0:
                tensor = v0._local_tensor.clone()
            else:
                raise NotImplementedError(f"Unsupported multi-dim DTensor placement on {k}: {placements}")
            if tuple(tensor.shape) != tuple(v0.shape):
                raise ValueError(f"Shape mismatch on {k}: got {tuple(tensor.shape)}, expected {tuple(v0.shape)}")
        elif isinstance(v0, torch.Tensor):
            tensor = v0.clone()
        else:
            raise TypeError(f"Unsupported checkpoint value type for {k}: {type(v0)}")
        merged_sd[k] = tensor.to(dtype=dtype)

    del shards

    config = AutoConfig.from_pretrained(actor_dir)
    if getattr(config, "tie_word_embeddings", False) and "lm_head.weight" not in merged_sd and "model.embed_tokens.weight" in merged_sd:
        merged_sd["lm_head.weight"] = merged_sd["model.embed_tokens.weight"]

    print(f"[merge] Instantiating HF model ({config.model_type}) and saving bf16 safetensors to {out_dir} ...")
    model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
    missing, unexpected = model.load_state_dict(merged_sd, strict=False)
    # Only allow tied lm_head.weight to be missing/handled by tie_weights
    real_missing = [m for m in missing if not (m == "lm_head.weight" and getattr(config, "tie_word_embeddings", False))]
    if real_missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={real_missing}, unexpected={unexpected}")
    if getattr(config, "tie_word_embeddings", False):
        model.tie_weights()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for fname in TOKENIZER_FILES:
        src = actor_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    total_gib = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 ** 3)
    print(f"[merge] Done: {out_dir} ({total_gib:.2f} GiB)")
    return out_dir


def _retry_upload(fn, label: str, max_attempts: int = 3) -> None:
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            fn()
            return
        except Exception as exc:
            last_exc = exc
            wait_s = 10 * attempt
            print(f"[modelscope][WARN] {label} failed (attempt {attempt}/{max_attempts}): {exc}", file=sys.stderr)
            if attempt < max_attempts:
                print(f"[modelscope] Retrying in {wait_s}s ...", file=sys.stderr)
                time.sleep(wait_s)
    raise last_exc


def resolve_modelscope_token() -> str:
    """Read ModelScope API token from MODELSCOPE_API_TOKEN or MODELSCOPE_TOKEN."""
    return (os.environ.get("MODELSCOPE_API_TOKEN") or os.environ.get("MODELSCOPE_TOKEN") or "").strip()


def _join_repo_path(*parts: str) -> str:
    return "/".join(p.strip("/") for p in parts if p and p.strip("/"))


def upload_to_modelscope(
    repo_id: str,
    token: str,
    bundle_path: Path | None = None,
    hf_root: Path | None = None,
    hf_dir: Path | None = None,
    repo_subdir: str = "",
    bundle_subdir: str = "",
    private: bool = True,
    max_attempts: int = 3,
    commit_message: str | None = None,
) -> None:
    """Upload lightweight summary bundle and/or merged HF checkpoints to ModelScope."""
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(token)

    rsub = repo_subdir.strip("/")
    bsub = bundle_subdir.strip("/")

    visibility = 1 if private else 5  # ModelVisibility.PRIVATE=1, PUBLIC=5
    try:
        api.create_model(model_id=repo_id, visibility=visibility)
        print(f"[modelscope] Created repo: {repo_id} (private={private})")
    except Exception as exc:
        print(f"[modelscope] Repo {repo_id} create skipped/exists ({exc}); continuing upload...")

    if bundle_path is not None and bundle_path.is_file():
        msg = commit_message or f"Upload {bundle_path.name}"
        bundle_repo_path = _join_repo_path(rsub, bsub, bundle_path.name)
        print(f"[modelscope] Uploading summary bundle: {bundle_path.name} -> {repo_id}/{bundle_repo_path}")
        _retry_upload(
            lambda p_repo=bundle_repo_path, m=msg: api.upload_file(
                path_or_fileobj=str(bundle_path),
                path_in_repo=p_repo,
                repo_id=repo_id,
                repo_type="model",
                token=token,
                commit_message=m,
            ),
            label=f"bundle {bundle_path.name}",
            max_attempts=max_attempts,
        )

    repo_tag = hashlib.sha256(f"{repo_id}/{rsub}".encode()).hexdigest()[:10]

    if hf_dir is not None and hf_dir.is_dir():
        marker = hf_dir / f".uploaded_{repo_tag}"
        if marker.is_file():
            print(f"[modelscope] Skipping already-uploaded HF checkpoint: {hf_dir.name}")
        else:
            path_in_repo = _join_repo_path(rsub, "hf_exports", hf_dir.name)
            msg = commit_message or f"Upload HF checkpoint {hf_dir.name}"
            print(f"[modelscope] Uploading single HF checkpoint folder: {hf_dir.name} -> {repo_id}/{path_in_repo}")
            _retry_upload(
                lambda d=hf_dir, p_repo=path_in_repo, m=msg: api.upload_folder(
                    repo_id=repo_id,
                    folder_path=str(d),
                    path_in_repo=p_repo,
                    repo_type="model",
                    token=token,
                    commit_message=m,
                ),
                label=f"folder {hf_dir.name}",
                max_attempts=max_attempts,
            )
            marker.write_text(f"{repo_id}/{rsub}\n")

    if hf_root is not None and hf_root.is_dir():
        for ckpt_dir in sorted(p for p in hf_root.iterdir() if p.is_dir() and not p.name.endswith(".tmp")):
            marker = ckpt_dir / f".uploaded_{repo_tag}"
            if marker.is_file():
                print(f"[modelscope] Skipping already-uploaded HF checkpoint: {ckpt_dir.name}")
                continue
            path_in_repo = _join_repo_path(rsub, "hf_exports", ckpt_dir.name)
            print(f"[modelscope] Uploading HF checkpoint folder: {ckpt_dir.name} -> {repo_id}/{path_in_repo}")
            _retry_upload(
                lambda d=ckpt_dir, p_repo=path_in_repo: api.upload_folder(
                    repo_id=repo_id,
                    folder_path=str(d),
                    path_in_repo=p_repo,
                    repo_type="model",
                    token=token,
                    commit_message=f"Upload HF checkpoint {d.name}",
                ),
                label=f"folder {ckpt_dir.name}",
                max_attempts=max_attempts,
            )
            marker.write_text(f"{repo_id}/{rsub}\n")
    print(f"[modelscope] Upload complete: https://modelscope.cn/models/{repo_id}")


def verify_hf_checkpoint_dir(ckpt_dir: Path) -> Path:
    """Verify a local merged HuggingFace checkpoint directory is complete and non-empty."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"HF checkpoint directory does not exist: {ckpt_dir}")
    config_file = ckpt_dir / "config.json"
    if not config_file.is_file() or config_file.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty config.json in {ckpt_dir}")
    if not ((ckpt_dir / "tokenizer.json").is_file() or (ckpt_dir / "tokenizer_config.json").is_file()):
        raise FileNotFoundError(f"Missing tokenizer files (tokenizer.json / tokenizer_config.json) in {ckpt_dir}")

    index_file = ckpt_dir / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        if not shard_names:
            raise ValueError(f"Empty weight_map in {index_file}")
        for shard in shard_names:
            shard_path = ckpt_dir / shard
            if not shard_path.is_file() or shard_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing or empty weight shard referenced by index: {shard_path}")
    else:
        shards = sorted(ckpt_dir.glob("*.safetensors"))
        if not shards or any(s.stat().st_size == 0 for s in shards):
            raise FileNotFoundError(f"No valid non-empty .safetensors weight files found in {ckpt_dir}")
    return ckpt_dir


def download_hf_checkpoint_from_modelscope(
    repo_id: str,
    subpath: str,
    cache_dir: Path,
    token: str | None = None,
    max_attempts: int = 3,
) -> Path:
    """Download a merged HF checkpoint subfolder from ModelScope into a reusable cache and verify it."""
    subpath_clean = subpath.strip("/")
    cache_dir = cache_dir.expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Check if already present in local ModelScope cache layout before making network calls.
    candidate_cached = cache_dir / repo_id / subpath_clean
    if candidate_cached.is_dir():
        try:
            verify_hf_checkpoint_dir(candidate_cached)
            print(f"[modelscope] Reusing verified cached checkpoint: {candidate_cached}", file=sys.stderr)
            return candidate_cached
        except Exception:
            pass

    from modelscope.hub.api import HubApi
    from modelscope.hub.snapshot_download import snapshot_download

    result_box: dict[str, Path] = {}

    def _do_download() -> None:
        with contextlib.redirect_stdout(sys.stderr):
            if token:
                HubApi().login(token)
            snap_dir = Path(
                snapshot_download(
                    model_id=repo_id,
                    allow_patterns=[f"{subpath_clean}/*"],
                    cache_dir=str(cache_dir),
                )
            )
        ckpt_dir = snap_dir / subpath_clean
        verify_hf_checkpoint_dir(ckpt_dir)
        result_box["path"] = ckpt_dir

    _retry_upload(_do_download, label=f"download {repo_id}/{subpath_clean}", max_attempts=max_attempts)
    ckpt_path = result_box["path"]
    print(f"[modelscope] Verified checkpoint ready: {ckpt_path}", file=sys.stderr)
    return ckpt_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge", help="Merge one FSDP actor directory into standard HF safetensors.")
    m.add_argument("--actor-dir", type=Path, required=True)
    m.add_argument("--out-dir", type=Path, required=True)

    u = sub.add_parser("upload", help="Upload summary bundle and/or HF checkpoints to ModelScope.")
    u.add_argument(
        "--repo-id",
        default=os.environ.get("MODELSCOPE_REPO", DEFAULT_MODELSCOPE_REPO) or DEFAULT_MODELSCOPE_REPO,
        help=f"ModelScope upload repo id (default: {DEFAULT_MODELSCOPE_REPO}).",
    )
    u.add_argument("--bundle", type=Path, default=None)
    u.add_argument("--hf-root", type=Path, default=None)
    u.add_argument(
        "--hf-dir",
        type=Path,
        default=None,
        help="Upload a single merged HF checkpoint directory to [<repo-subdir>/]hf_exports/<basename>/.",
    )
    u.add_argument(
        "--repo-subdir",
        default="",
        help="Optional top-level subdirectory inside the ModelScope repo to isolate uploads.",
    )
    u.add_argument(
        "--bundle-subdir",
        default="",
        help="Optional subdirectory under --repo-subdir for bundle files (e.g. 'live' or 'bundles').",
    )
    u.add_argument("--commit-message", default=None, help="Optional custom commit message for bundle or --hf-dir upload.")
    u.add_argument("--public", action="store_true", help="Create public repo (default: private).")

    d = sub.add_parser("download-ckpt", help="Download and verify a merged HF checkpoint subfolder from ModelScope.")
    d.add_argument("--repo-id", default=DEFAULT_ARM2_S60_REPO, help=f"Source ModelScope repo (default: {DEFAULT_ARM2_S60_REPO}).")
    d.add_argument("--subpath", default=DEFAULT_ARM2_S60_SUBPATH, help=f"Subfolder path in repo (default: {DEFAULT_ARM2_S60_SUBPATH}).")
    d.add_argument("--cache-dir", type=Path, required=True, help="Reusable ModelScope cache directory.")

    v = sub.add_parser("verify-ckpt", help="Verify a local merged HF checkpoint directory is complete.")
    v.add_argument("--ckpt-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "merge":
        merge_fsdp_to_hf(args.actor_dir.resolve(), args.out_dir.resolve())
    elif args.cmd == "upload":
        token = resolve_modelscope_token()
        if not token:
            print(
                "ERROR: MODELSCOPE_API_TOKEN (or MODELSCOPE_TOKEN) environment variable is required for upload.",
                file=sys.stderr,
            )
            sys.exit(1)
        upload_to_modelscope(
            repo_id=args.repo_id,
            token=token,
            bundle_path=args.bundle.resolve() if args.bundle else None,
            hf_root=args.hf_root.resolve() if args.hf_root else None,
            hf_dir=args.hf_dir.resolve() if args.hf_dir else None,
            repo_subdir=args.repo_subdir,
            bundle_subdir=args.bundle_subdir,
            private=not args.public,
            commit_message=args.commit_message,
        )
    elif args.cmd == "download-ckpt":
        token = resolve_modelscope_token() or None
        ckpt_path = download_hf_checkpoint_from_modelscope(
            repo_id=args.repo_id,
            subpath=args.subpath,
            cache_dir=args.cache_dir,
            token=token,
        )
        print(str(ckpt_path))
    elif args.cmd == "verify-ckpt":
        ckpt_path = verify_hf_checkpoint_dir(args.ckpt_dir.expanduser().resolve())
        print(str(ckpt_path))


if __name__ == "__main__":
    main()
