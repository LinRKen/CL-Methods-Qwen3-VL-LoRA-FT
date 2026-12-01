"""Read/validate gradient records without importing torch or initializing CUDA."""
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .gradient_io import SCHEMA, sha256


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def child(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Unsafe record path: " + str(relative))
    resolved = (root / path).resolve(strict=True)
    if root not in resolved.parents:
        raise ValueError("Record file escapes its directory: " + str(relative))
    return resolved


def checked_file(root, entry):
    path = child(root, entry["file"])
    if not path.is_file() or sha256(path) != entry["sha256"]:
        raise ValueError("Record checksum mismatch: " + str(path))
    return path


def validate_record(directory):
    root = Path(directory).resolve(strict=True)
    record = read_json(root / "manifest.json")
    if record.get("schema") != SCHEMA or record.get("status") != "complete":
        raise ValueError("Expected a complete lora-gradient-v1 record")
    world_size = record["world_size"]
    if type(world_size) is not int or world_size < 1:
        raise ValueError("Invalid record world_size")
    batches = record.get("batch", [])
    if len(batches) != world_size or {b["rank"] for b in batches} != set(range(world_size)):
        raise ValueError("Incomplete per-rank effective batch cache")
    for batch in batches:
        checked_file(root, batch)
    if "resolved_config_sha256" in record:
        if sha256(root / "resolved_config.yaml") != record["resolved_config_sha256"]:
            raise ValueError("Resolved configuration checksum mismatch")
    states = record.get("state_reports", [])
    if len(states) != world_size:
        raise ValueError("Missing replay state reports")
    ranks = set()
    for entry in states:
        path = checked_file(root, entry) if isinstance(entry, dict) else child(root, entry)
        state = read_json(path)
        if (state.get("unchanged") is not True or state.get("rng_restored") is not True
                or state.get("before") != state.get("after")):
            raise ValueError("Replay state verification failed: " + str(path))
        ranks.add(state["rank"])
    if ranks != set(range(world_size)):
        raise ValueError("Replay report rank mismatch")
    stage_maps, paths = {}, {}
    for stage in ("before", "after"):
        metadata = read_json(root / stage / "manifest.json")
        if metadata != record["stages"][stage]:
            raise ValueError("Stage metadata mismatch: " + stage)
        paths[stage] = checked_file(root, metadata)
        parameters = metadata["parameters"]
        mapping = {entry["name"]: entry for entry in parameters}
        if not mapping or len(mapping) != len(parameters):
            raise ValueError("Empty or repeated parameter names")
        with safe_open(str(paths[stage]), framework="np") as handle:
            expected = {name for name, entry in mapping.items() if entry["status"] != "missing"}
            if set(handle.keys()) != expected:
                raise ValueError("Tensor inventory does not match parameter statuses")
            for name, entry in mapping.items():
                if (not (".lora_A." in name or ".lora_B." in name)
                        or len(entry["shape"]) != 2 or min(entry["shape"]) < 1
                        or entry["status"] not in ("missing", "zero", "present")):
                    raise ValueError("Invalid LoRA gradient entry: " + name)
                if entry["status"] == "missing":
                    if entry["observed_ranks"] != 0:
                        raise ValueError("Missing gradient was observed: " + name)
                    continue
                value = handle.get_tensor(name)
                if (list(value.shape) != entry["shape"] or value.dtype != np.float32
                        or not np.isfinite(value).all() or entry["observed_ranks"] != world_size
                        or (not np.any(value)) != (entry["status"] == "zero")):
                    raise ValueError("Invalid, incomplete or nonfinite gradient: " + name)
        stage_maps[stage] = mapping
    if set(stage_maps["before"]) != set(stage_maps["after"]):
        raise ValueError("Before/after parameter inventories differ")
    for name in stage_maps["before"]:
        if stage_maps["before"][name]["shape"] != stage_maps["after"][name]["shape"]:
            raise ValueError("Before/after shape mismatch: " + name)
    return root, record, stage_maps, paths
