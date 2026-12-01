"""Versioned, CPU-readable artifacts for exploratory LoRA gradient probes."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import tempfile

SCHEMA = "lora-gradient-v1"
RESULT_ROOT = "/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization"
RECORD_ROOT = RESULT_ROOT + "/gradient-records"
HEATMAP_ROOT = RESULT_ROOT + "/heatmaps"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = handle.name
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def record_directory(args):
    if args.gradient_record_dir:
        path = Path(args.gradient_record_dir)
    else:
        parts = (args.run_name or "").split("/")
        if len(parts) != 3:
            output = Path(args.output_dir)
            parts = ["standalone", output.parent.name, output.name]
        if any(not part or part in (".", "..") for part in parts):
            raise ValueError("Gradient recording requires three safe experiment/run/job identifiers")
        path = Path(args.gradient_record_root).joinpath(*parts)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("gradient_record_dir/root must be absolute without '..'")
    return path


def provenance(repo):
    repo = Path(repo)
    def git(*argv):
        try:
            return subprocess.check_output(["git", "-C", str(repo), *argv], text=True).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None
    versions = {}
    for package in ("torch", "transformers", "accelerate", "deepspeed", "peft", "safetensors", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "versions": versions, "sources": {str(p.relative_to(repo)): sha256(p)
             for p in sorted((repo / "qwen-vl-finetune/qwenvl/train").glob("*.py"))}}
