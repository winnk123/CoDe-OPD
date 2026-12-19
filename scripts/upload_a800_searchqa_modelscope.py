#!/usr/bin/env python3
"""Package and upload A800 Search-QA experiment artifacts to a private ModelScope repo.

Default repository: zcy12333/CoDe-OPD-StageA-SearchQA-A800 (private)
Source directory  : /mnt/tank/milkyway/rsipo_exp/logs

What it uploads by mode (NEVER uploads .pt/.pth FSDP/optimizer shards):
  - recommended (default):
      1) logs_and_configs.tar.{zst|gz}  (.log, configs, eval JSON/CSV, scripts, metrics)
      2) trajectories_jsonl.tar.{zst|gz} (all .jsonl training/eval trajectories, compressed)
      3) Selected key HF .safetensors checkpoints (~7 ckpts):
           - pure_grpo      : steps 60, 150, 180
           - early_stop_60  : steps 60, 150
           - rsipo          : step  150
           - seed           : step  150
  - minimal:
      1) logs_and_configs + trajectories_jsonl (compressed)
      2) 4 core HF .safetensors checkpoints: pure_grpo (60, 150), early_stop_60 (60, 150)
  - logs_only:
      1) logs_and_configs + trajectories_jsonl (compressed), zero model weights

Usage:
  # Step 1: Dry-run first to inspect discovered files & exact sizes
  python3 upload_a800_searchqa_modelscope.py --dry-run

  # Step 2: Export ModelScope token and upload (private repo)
  export MODELSCOPE_API_TOKEN="your_token_here"
  python3 upload_a800_searchqa_modelscope.py --mode recommended
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

DEFAULT_LOGS_DIR = Path("/mnt/tank/milkyway/rsipo_exp/logs")
DEFAULT_STAGE_DIR = Path("/mnt/tank/milkyway/rsipo_exp/ms_upload_staging")
DEFAULT_REPO_ID = "zcy12333/CoDe-OPD-StageA-SearchQA-A800"

SKIP_WEIGHT_EXTS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".optim"}
HF_AUX_EXTS = {".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken"}

# Target steps per canonical experiment group
TARGET_STEPS = {
    "recommended": {
        "pure_grpo": {60, 150, 180},
        "early_stop_60": {60, 150},
        "rsipo": {150},
        "seed": {150},
    },
    "minimal": {
        "pure_grpo": {60, 150},
        "early_stop_60": {60, 150},
        "rsipo": set(),
        "seed": set(),
    },
    "logs_only": {},
}


def fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{n} B"


def classify_experiment(rel_path_str: str) -> str:
    parts = [p.lower() for p in Path(rel_path_str).parts]
    top = parts[0] if parts else rel_path_str.lower()
    full = rel_path_str.lower()
    for s in (top, full):
        if "early" in s and ("60" in s or "stop" in s):
            return "early_stop_60"
        if "rsipo" in s:
            return "rsipo"
        if "pure" in s and "grpo" in s:
            return "pure_grpo"
        # Match experiment named SEED (avoid matching suffix like _seed0 / _seed42)
        if re.search(r"(^|[/_\-])seed($|[/_\-](?!\d))", s):
            return "seed"
        if "grpo" in s:
            return "pure_grpo"
    return "other"


def extract_step(rel_path_str: str) -> int | None:
    # Prefer explicit global_step_N / step_N / step-N / ckpt_N / iter_N patterns
    matches = re.findall(r"(?:global_step|step|ckpt|iter)[_\-]?(\d+)", rel_path_str, flags=re.IGNORECASE)
    if matches:
        return int(matches[-1])
    return None


def find_safetensors_dirs(logs_dir: Path) -> list[dict]:
    """Find every directory containing at least one *.safetensors file."""
    dir_map: dict[Path, list[Path]] = {}
    for p in logs_dir.rglob("*.safetensors"):
        if p.is_file():
            dir_map.setdefault(p.parent, []).append(p)

    results = []
    for d in sorted(dir_map.keys()):
        rel = d.relative_to(logs_dir)
        rel_str = rel.as_posix()
        exp = classify_experiment(rel_str)
        step = extract_step(rel_str)
        # Only include standard HF model files inside the checkpoint folder (never stray .pt files)
        files = [
            f for f in sorted(d.iterdir())
            if f.is_file() and f.suffix.lower() not in {".pt", ".pth", ".ckpt", ".optim"}
        ]
        total_bytes = sum(f.stat().st_size for f in files)
        repo_subdir = f"checkpoints/{exp}_step_{step}" if step is not None else f"checkpoints/{rel_str.replace('/', '__')}"
        results.append({
            "dir": d,
            "rel": rel_str,
            "exp": exp,
            "step": step,
            "files": files,
            "size_bytes": total_bytes,
            "repo_subdir": repo_subdir,
        })
    return results


def scan_non_weight_files(logs_dir: Path, hf_dirs: set[Path]) -> tuple[list[Path], list[Path], int]:
    """Scan all non-weight files, splitting .jsonl trajectories from logs/configs/other."""
    jsonl_files: list[Path] = []
    log_cfg_files: list[Path] = []
    skipped_weight_bytes = 0

    for root, dirs, files in os.walk(logs_dir):
        root_p = Path(root)
        # Skip inside HF safetensors dirs (handled separately)
        if root_p in hf_dirs:
            dirs[:] = []
            continue
        for fname in sorted(files):
            fp = root_p / fname
            if fp.is_symlink() or not fp.is_file():
                continue
            ext = fp.suffix.lower()
            if ext in SKIP_WEIGHT_EXTS:
                skipped_weight_bytes += fp.stat().st_size
                continue
            if ext == ".jsonl":
                jsonl_files.append(fp)
            else:
                log_cfg_files.append(fp)

    return log_cfg_files, jsonl_files, skipped_weight_bytes


def compress_file_list(
    logs_dir: Path,
    files: list[Path],
    out_base: Path,
    threads: int = 8,
) -> Path | None:
    """Create a compressed tar archive (.tar.zst if zstd exists, else .tar.gz)."""
    if not files:
        return None
    out_base.parent.mkdir(parents=True, exist_ok=True)
    rel_list_file = out_base.parent / f".{out_base.name}.filelist.txt"
    rel_paths = [f.relative_to(logs_dir).as_posix() for f in files]
    rel_list_file.write_text("\n".join(rel_paths) + "\n", encoding="utf-8")

    has_zstd = shutil.which("zstd") is not None
    has_tar = shutil.which("tar") is not None
    if has_tar and has_zstd:
        out_path = out_base.with_suffix(".tar.zst")
        print(f"[pack] Creating {out_path.name} ({len(files)} files) via tar + zstd -T{threads} ...")
        cmd = [
            "tar", "-C", str(logs_dir),
            "--files-from", str(rel_list_file),
            "-I", f"zstd -3 -T{threads}",
            "-cf", str(out_path),
        ]
        subprocess.run(cmd, check=True)
    elif has_tar and shutil.which("pigz") is not None:
        out_path = out_base.with_suffix(".tar.gz")
        print(f"[pack] Creating {out_path.name} ({len(files)} files) via tar + pigz -p{threads} ...")
        cmd = [
            "tar", "-C", str(logs_dir),
            "--files-from", str(rel_list_file),
            "-I", f"pigz -p {threads}",
            "-cf", str(out_path),
        ]
        subprocess.run(cmd, check=True)
    elif has_tar:
        out_path = out_base.with_suffix(".tar.gz")
        print(f"[pack] Creating {out_path.name} ({len(files)} files) via tar -czf ...")
        cmd = [
            "tar", "-C", str(logs_dir),
            "--files-from", str(rel_list_file),
            "-czf", str(out_path),
        ]
        subprocess.run(cmd, check=True)
    else:
        out_path = out_base.with_suffix(".tar.gz")
        print(f"[pack] Creating {out_path.name} ({len(files)} files) via Python tarfile ...")
        with tarfile.open(out_path, "w:gz") as tf:
            for fp, rp in zip(files, rel_paths):
                tf.add(fp, arcname=rp)

    rel_list_file.unlink(missing_ok=True)
    print(f"[pack] Done: {out_path} ({fmt_bytes(out_path.stat().st_size)})")
    return out_path


def build_readme(repo_id: str, mode: str, manifest: dict) -> str:
    ckpt_lines = "\n".join(
        f"- `{c['repo_subdir']}` (`{c['rel']}`, {fmt_bytes(c['size_bytes'])})"
        for c in manifest["selected_checkpoints"]
    ) or "- None (`logs_only` mode)"
    return (
        f"# {repo_id.split('/')[-1]}\n\n"
        f"Private ModelScope archive for A800 Search-QA baseline experiments "
        f"(`Pure GRPO`, `Early Stop 60`, `SEED`, `RSIPO`).\n\n"
        f"- **Archive Mode**: `{mode}`\n"
        f"- **Created (UTC)**: `{manifest['created_utc']}`\n"
        f"- **Excluded**: All `.pt` / `.pth` FSDP & optimizer shards "
        f"({fmt_bytes(manifest['skipped_weight_bytes'])})\n\n"
        f"## Included Bundles\n"
        f"- `logs_and_configs.tar.*`: all `.log`, configs, eval summaries, scripts "
        f"({manifest['n_log_cfg_files']} files, raw {fmt_bytes(manifest['raw_log_cfg_bytes'])})\n"
        f"- `trajectories_jsonl.tar.*`: all `.jsonl` training/eval trajectories "
        f"({manifest['n_jsonl_files']} files, raw {fmt_bytes(manifest['raw_jsonl_bytes'])})\n"
        f"- `MANIFEST.json`: exact inventory of archived files & checkpoints\n\n"
        f"## Included HF `.safetensors` Checkpoints\n"
        f"{ckpt_lines}\n"
    )


def upload_to_modelscope(
    repo_id: str,
    token: str,
    stage_dir: Path,
    selected_ckpts: list[dict],
    private: bool = True,
) -> None:
    from modelscope.hub.api import HubApi

    api = HubApi()
    api.login(token)

    visibility = 1 if private else 5  # 1=PRIVATE, 5=PUBLIC
    try:
        api.create_model(model_id=repo_id, visibility=visibility)
        print(f"[modelscope] Created repo: {repo_id} (private={private})")
    except Exception as exc:
        print(f"[modelscope] Repo create skipped/exists ({exc}); continuing upload...")

    # 1. Upload top-level archives + MANIFEST.json + README.md
    for fname in sorted(p.name for p in stage_dir.iterdir() if p.is_file()):
        fpath = stage_dir / fname
        print(f"[modelscope] Uploading file: {fname} ({fmt_bytes(fpath.stat().st_size)}) -> {repo_id}/{fname}")
        api.upload_file(
            path_or_fileobj=str(fpath),
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="model",
            token=token,
            commit_message=f"Upload {fname}",
        )

    # 2. Upload each selected HF safetensors checkpoint directory individually (resumable per checkpoint)
    for ckpt in selected_ckpts:
        src_dir = Path(ckpt["dir"])
        dst_subdir = ckpt["repo_subdir"]
        print(
            f"[modelscope] Uploading checkpoint: {ckpt['rel']} "
            f"({fmt_bytes(ckpt['size_bytes'])}) -> {repo_id}/{dst_subdir}"
        )
        # Stage a clean symlink-free or clean-file copy only if stray .pt files exist in src_dir
        has_stray_pt = any(
            f.is_file() and f.suffix.lower() in {".pt", ".pth", ".ckpt", ".optim"}
            for f in src_dir.iterdir()
        )
        if has_stray_pt:
            clean_dir = stage_dir / "_tmp_ckpt" / dst_subdir.replace("/", "__")
            if clean_dir.exists():
                shutil.rmtree(clean_dir)
            clean_dir.mkdir(parents=True, exist_ok=True)
            for f in ckpt["files"]:
                os.link(f, clean_dir / f.name)
            upload_src = clean_dir
        else:
            upload_src = src_dir

        api.upload_folder(
            repo_id=repo_id,
            folder_path=str(upload_src),
            path_in_repo=dst_subdir,
            repo_type="model",
            token=token,
            commit_message=f"Upload HF checkpoint {dst_subdir}",
        )
        if has_stray_pt:
            shutil.rmtree(upload_src, ignore_errors=True)

    print(f"\n[modelscope] All uploads complete: https://modelscope.cn/models/{repo_id}/files")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR, help="Root logs directory on A800")
    p.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR, help="Staging dir for compressed archives")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID, help=f"ModelScope repo id (default: {DEFAULT_REPO_ID})")
    p.add_argument("--mode", choices=("recommended", "minimal", "logs_only"), default="recommended")
    p.add_argument("--all-safetensors", action="store_true", help="Override mode and include ALL .safetensors dirs")
    p.add_argument(
        "--include-ckpt-dir",
        action="append",
        default=[],
        help="Force-include a specific checkpoint dir (relative to --logs-dir); repeatable",
    )
    p.add_argument("--threads", type=int, default=8, help="Compression threads for zstd/pigz")
    p.add_argument("--skip-pack", action="store_true", help="Reuse already-packed archives in --stage-dir")
    p.add_argument("--dry-run", action="store_true", help="Inspect discovered files & sizes without packing/uploading")
    p.add_argument("--public", action="store_true", help="Create public repo (default: private)")
    p.add_argument("--unset-proxy", action="store_true", help="Unset proxy env vars before uploading to ModelScope")
    args = p.parse_args()

    if args.unset_proxy:
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            os.environ.pop(k, None)

    logs_dir = args.logs_dir.resolve()
    if not logs_dir.is_dir():
        print(f"ERROR: logs directory not found: {logs_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"[scan] Scanning {logs_dir} ...")
    all_ckpts = find_safetensors_dirs(logs_dir)
    hf_dir_set = {c["dir"] for c in all_ckpts}
    log_cfg_files, jsonl_files, skipped_weight_bytes = scan_non_weight_files(logs_dir, hf_dir_set)

    # Filter checkpoints according to mode
    force_set = {s.strip("/") for s in args.include_ckpt_dir}
    target_map = TARGET_STEPS[args.mode]
    selected_ckpts = []
    skipped_ckpts = []
    for c in all_ckpts:
        in_force = c["rel"].strip("/") in force_set
        in_mode = (
            args.all_safetensors
            or (c["exp"] in target_map and c["step"] in target_map[c["exp"]])
        )
        if in_force or in_mode:
            selected_ckpts.append(c)
        else:
            skipped_ckpts.append(c)

    # Deduplicate repo_subdir if two checkpoints collide
    seen_subdirs: dict[str, int] = {}
    for c in selected_ckpts:
        sub = c["repo_subdir"]
        if sub in seen_subdirs:
            seen_subdirs[sub] += 1
            c["repo_subdir"] = f"{sub}__{seen_subdirs[sub]}"
        else:
            seen_subdirs[sub] = 1

    raw_log_cfg_bytes = sum(f.stat().st_size for f in log_cfg_files)
    raw_jsonl_bytes = sum(f.stat().st_size for f in jsonl_files)
    sel_ckpt_bytes = sum(c["size_bytes"] for c in selected_ckpts)
    skip_ckpt_bytes = sum(c["size_bytes"] for c in skipped_ckpts)

    print("\n================ UPLOAD PLAN SUMMARY ================")
    print(f"Target ModelScope Repo : {args.repo_id} ({'PUBLIC' if args.public else 'PRIVATE'})")
    print(f"Mode                   : {args.mode}{' (+all-safetensors)' if args.all_safetensors else ''}")
    print(f"Logs / Configs / Misc  : {len(log_cfg_files):5d} files | raw {fmt_bytes(raw_log_cfg_bytes)}")
    print(f"Trajectories (.jsonl)  : {len(jsonl_files):5d} files | raw {fmt_bytes(raw_jsonl_bytes)} (est. ~3-4 GiB compressed)")
    print(f"Selected .safetensors  : {len(selected_ckpts):5d} dirs  | {fmt_bytes(sel_ckpt_bytes)}")
    print(f"Skipped  .safetensors  : {len(skipped_ckpts):5d} dirs  | {fmt_bytes(skip_ckpt_bytes)}")
    print(f"Excluded .pt/.pth/etc  : {fmt_bytes(skipped_weight_bytes)}")

    print("\n--- Selected HF .safetensors Checkpoints ---")
    for c in selected_ckpts:
        print(f"  [KEEP] exp={c['exp']:14s} step={str(c['step']):>4s} | {fmt_bytes(c['size_bytes']):>10s} | {c['rel']} -> {c['repo_subdir']}")
    if not selected_ckpts:
        print("  (none)")

    print("\n--- Skipped HF .safetensors Checkpoints ---")
    for c in skipped_ckpts:
        print(f"  [SKIP] exp={c['exp']:14s} step={str(c['step']):>4s} | {fmt_bytes(c['size_bytes']):>10s} | {c['rel']}")
    if not skipped_ckpts:
        print("  (none)")

    if args.dry_run:
        print("\n[dry-run] No files packed or uploaded. Review the [KEEP]/[SKIP] list above.")
        print("          If any desired checkpoint was marked [SKIP], pass --include-ckpt-dir <rel_path>.")
        return

    token = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    if not token:
        print("ERROR: MODELSCOPE_API_TOKEN environment variable is required.", file=sys.stderr)
        print('Run: export MODELSCOPE_API_TOKEN="your_modelscope_token"', file=sys.stderr)
        sys.exit(1)

    stage_dir = args.stage_dir.resolve()
    stage_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "repo_id": args.repo_id,
        "mode": args.mode,
        "logs_dir": str(logs_dir),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_log_cfg_files": len(log_cfg_files),
        "raw_log_cfg_bytes": raw_log_cfg_bytes,
        "n_jsonl_files": len(jsonl_files),
        "raw_jsonl_bytes": raw_jsonl_bytes,
        "skipped_weight_bytes": skipped_weight_bytes,
        "selected_checkpoints": [
            {
                "rel": c["rel"],
                "exp": c["exp"],
                "step": c["step"],
                "size_bytes": c["size_bytes"],
                "repo_subdir": c["repo_subdir"],
                "files": [f.name for f in c["files"]],
            }
            for c in selected_ckpts
        ],
    }

    if not args.skip_pack:
        compress_file_list(logs_dir, log_cfg_files, stage_dir / "logs_and_configs", threads=args.threads)
        compress_file_list(logs_dir, jsonl_files, stage_dir / "trajectories_jsonl", threads=args.threads)
    else:
        print(f"[pack] --skip-pack set; reusing existing archives in {stage_dir}")

    (stage_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage_dir / "README.md").write_text(build_readme(args.repo_id, args.mode, manifest), encoding="utf-8")

    upload_to_modelscope(
        repo_id=args.repo_id,
        token=token,
        stage_dir=stage_dir,
        selected_ckpts=selected_ckpts,
        private=not args.public,
    )


if __name__ == "__main__":
    main()
