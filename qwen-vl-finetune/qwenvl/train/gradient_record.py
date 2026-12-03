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


def validate_record(directory, final_adapter_dir=None):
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
    if record.get("parameter_snapshots") is not None:
        snapshot_data = validate_parameter_snapshots(root, record)
        if final_adapter_dir is not None:
            _validate_saved_adapter_matches(snapshot_data, final_adapter_dir)
    return root, record, stage_maps, paths


def validate_parameter_snapshots(directory, record=None):
    """Validate same-run, full A/B snapshots after update 1 and at train end."""
    root = Path(directory).resolve(strict=True)
    record = record or read_json(root / "manifest.json")
    snapshots = record.get("parameter_snapshots")
    if (not isinstance(snapshots, dict) or snapshots.get("schema") != "lora-parameter-snapshots-v1"
            or snapshots.get("status") != "complete"):
        raise ValueError("Expected complete LoRA parameter snapshots")
    training = record.get("configuration", {}).get("training", {})
    if training.get("lora_parameter_record") is not True:
        raise ValueError("Training configuration did not enable parameter snapshots")
    run_name = training.get("run_name")
    if not run_name or snapshots.get("source_run_name") != run_name:
        raise ValueError("Parameter snapshots are not bound to this training run")
    if set(snapshots.get("stages", {})) != {"step1", "final"}:
        raise ValueError("Expected exactly step1 and final parameter snapshots")
    if snapshots.get("final_global_step") != record.get("final_global_step"):
        raise ValueError("Parameter snapshot final step differs from training record")
    stage_maps, paths = {}, {}
    for stage in ("step1", "final"):
        metadata = read_json(child(root, "parameters/" + stage + "/manifest.json"))
        if metadata != snapshots["stages"][stage]:
            raise ValueError("Parameter snapshot metadata mismatch: " + stage)
        expected_capture = "after_first_optimizer_update" if stage == "step1" else "training_end"
        if metadata.get("capture") != expected_capture:
            raise ValueError("Incorrect parameter snapshot timing: " + stage)
        if stage == "step1" and metadata.get("global_step") != 1:
            raise ValueError("step1 snapshot was not captured after optimizer update 1")
        if stage == "final" and metadata.get("global_step") != record.get("final_global_step"):
            raise ValueError("Final parameter snapshot global_step mismatch")
        path = checked_file(root, metadata)
        paths[stage] = path
        adapter_config = metadata.get("adapter_config")
        if adapter_config is not None:
            config_path = checked_file(root, adapter_config)
            config = read_json(config_path)
            if not isinstance(config, dict) or not config.get("target_modules") or not config.get("r"):
                raise ValueError("Invalid PEFT adapter configuration: " + str(config_path))
        entries = metadata.get("parameters", [])
        mapping, tensor_keys = {}, set()
        with safe_open(str(path), framework="np") as handle:
            for entry in entries:
                name, key = entry.get("name"), entry.get("tensor_key")
                if (not isinstance(name, str) or not (".lora_A." in name or ".lora_B." in name)
                        or entry.get("status") not in ("zero", "present")
                        or entry.get("dtype") != "torch.float32"
                        or len(entry.get("shape", [])) != 2 or min(entry["shape"]) < 1
                        or not isinstance(key, str) or key in tensor_keys or name in mapping):
                    raise ValueError("Invalid LoRA parameter snapshot entry: " + repr(entry))
                value = handle.get_tensor(key)
                if (list(value.shape) != entry["shape"] or value.dtype != np.float32
                        or not np.isfinite(value).all()
                        or (not np.any(value)) != (entry["status"] == "zero")):
                    raise ValueError("Incomplete or invalid LoRA parameter tensor: " + name)
                mapping[name] = entry
                tensor_keys.add(key)
            if not mapping or set(handle.keys()) != tensor_keys:
                raise ValueError("Parameter snapshot must contain all and only declared A/B matrices")
        stage_maps[stage] = mapping
    if set(stage_maps["step1"]) != set(stage_maps["final"]):
        raise ValueError("step1/final LoRA parameter inventories differ")
    for name in stage_maps["step1"]:
        if stage_maps["step1"][name]["shape"] != stage_maps["final"][name]["shape"]:
            raise ValueError("step1/final LoRA parameter shape mismatch: " + name)
    return root, snapshots, stage_maps, paths


def _validate_saved_adapter_matches(snapshot_data, adapter_directory):
    """Prove the final recorded snapshot equals the adapter saved by Trainer."""
    root, snapshots, stage_maps, paths = snapshot_data
    directory = Path(adapter_directory).resolve(strict=True)
    weight_path = directory / "adapter_model.safetensors"
    config_path = directory / "adapter_config.json"
    if not weight_path.is_file() or not config_path.is_file():
        raise ValueError("Expected a complete PEFT adapter in " + str(directory))
    final_entries = stage_maps["final"]
    with safe_open(str(paths["final"]), framework="np") as recorded, safe_open(str(weight_path), framework="pt", device="cpu") as saved:
        expected = {entry["tensor_key"] for entry in final_entries.values()}
        if set(saved.keys()) != expected:
            raise ValueError("Saved adapter tensor inventory differs from final snapshot")
        for name, entry in final_entries.items():
            first = recorded.get_tensor(entry["tensor_key"])
            # NumPy does not support BF16. Convert the saved adapter on CPU;
            # FP32 snapshots preserve these model values exactly.
            second = saved.get_tensor(entry["tensor_key"]).float().numpy()
            if first.shape != second.shape or not np.array_equal(first, second):
                raise ValueError("Saved adapter differs from final LoRA snapshot: " + name)
    snapshot_config = snapshots["stages"]["final"].get("adapter_config")
    if not snapshot_config:
        raise ValueError("Final parameter snapshot has no PEFT adapter configuration")
    config_file = checked_file(root, snapshot_config)
    if read_json(config_file) != read_json(config_path):
        raise ValueError("Saved adapter configuration differs from final snapshot")
