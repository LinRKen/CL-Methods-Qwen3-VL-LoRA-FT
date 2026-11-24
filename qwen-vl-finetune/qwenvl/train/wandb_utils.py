"""Resolve training GPU identities and preserve the W&B compatibility filter."""

from dataclasses import dataclass
import json
import os
import re
import sys
from typing import Tuple


_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", re.IGNORECASE)
_GPU_INDEX = re.compile(r"(?:0|[1-9][0-9]*)")


def _pci_bus_key(value):
    parts = str(value).strip().lower().replace(".", ":").split(":")
    if len(parts) != 4 or any(not re.fullmatch(r"[0-9a-fA-F]+", part) for part in parts):
        raise ValueError("Invalid NVML PCI bus identity")
    try:
        domain, bus, device, function = (int(part, 16) for part in parts)
    except ValueError as error:
        raise ValueError("Invalid NVML PCI bus identity") from error
    if not (0 <= domain <= 0xFFFFFFFF and 0 <= bus <= 0xFF and 0 <= device <= 0x1F and 0 <= function <= 7):
        raise ValueError("Invalid NVML PCI bus identity")
    return domain, bus, device, function


def _pci_bus_id(pynvml, handle):
    info = pynvml.nvmlDeviceGetPciInfo(handle)
    value = getattr(info, "busId", None)
    if value is None:
        value = getattr(info, "busIdLegacy", None)
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("NVML returned no PCI bus identity")
    value = value.strip()
    _pci_bus_key(value)
    return value


@dataclass(frozen=True)
class TrainingGPUSelection:
    physical_ids: Tuple[int, ...]
    uuids: Tuple[str, ...]
    pci_bus_ids: Tuple[str, ...]


def prepare_training_gpu_selection() -> TrainingGPUSelection:
    """Resolve only selected physical IDs/UUIDs through NVML before CUDA imports.

    Physical indices are resolved to UUIDs before CUDA imports so logical CUDA
    ordinals cannot be mistaken for the user's physical GPU indices.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    selected = [item.strip() for item in visible.split(",")]
    if not visible.strip() or any(not item for item in selected):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES explicitly to physical GPU indices or full GPU UUIDs.")
    if any(not _GPU_INDEX.fullmatch(item) and not _GPU_UUID.fullmatch(item) for item in selected):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must contain physical indices or full GPU UUIDs.")
    normalized = [item.lower() if item.startswith("GPU-") else item for item in selected]
    if len(set(normalized)) != len(normalized):
        raise RuntimeError("CUDA_VISIBLE_DEVICES contains duplicate GPU identities.")

    try:
        import pynvml
    except ImportError as error:
        raise RuntimeError("Training GPU identity checks require nvidia-ml-py.") from error

    physical_ids, uuids, pci_bus_ids = [], [], []
    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        for item in selected:
            handle = (pynvml.nvmlDeviceGetHandleByIndex(int(item)) if item.isdecimal()
                      else pynvml.nvmlDeviceGetHandleByUUID(item))
            index = int(pynvml.nvmlDeviceGetIndex(handle))
            value = pynvml.nvmlDeviceGetUUID(handle)
            gpu_uuid = value.decode("ascii") if isinstance(value, bytes) else value
            pci_bus_id = _pci_bus_id(pynvml, handle)
            if (index < 0 or not isinstance(gpu_uuid, str) or not _GPU_UUID.fullmatch(gpu_uuid)
                    or (item.isdecimal() and index != int(item))
                    or (not item.isdecimal() and gpu_uuid.lower() != item.lower())):
                raise ValueError("NVML identity disagrees with the requested GPU")
            # Verify that the UUID resolves back to the same physical index and PCI device.
            uuid_handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            if (int(pynvml.nvmlDeviceGetIndex(uuid_handle)) != index
                    or _pci_bus_key(_pci_bus_id(pynvml, uuid_handle)) != _pci_bus_key(pci_bus_id)):
                raise ValueError("NVML index, UUID and PCI identities disagree")
            physical_ids.append(index)
            uuids.append(gpu_uuid)
            pci_bus_ids.append(pci_bus_id)
    except (pynvml.NVMLError, OSError, ValueError, UnicodeError) as error:
        raise RuntimeError(
            "Cannot resolve explicitly selected physical GPU index/UUID/PCI identities through NVML; "
            "refusing to initialize CUDA or fall back to other GPUs."
        ) from error
    finally:
        if initialized:
            pynvml.nvmlShutdown()

    if (len(set(physical_ids)) != len(physical_ids)
            or len({value.lower() for value in uuids}) != len(uuids)
            or len({_pci_bus_key(value) for value in pci_bus_ids}) != len(pci_bus_ids)):
        raise RuntimeError("Training GPU selection resolves to duplicate physical devices.")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
    return TrainingGPUSelection(tuple(physical_ids), tuple(uuids), tuple(pci_bus_ids))


def configure_wandb_gpu_monitoring(training_args, selection: TrainingGPUSelection) -> None:
    """Validate the common selection before the W&B/SwanLab compatibility hook.

    Keep W&B's physical NVML index filter for existing callers. The SwanLab
    adapter disables native system probes and samples this same selection.
    """
    report_to = training_args.report_to or []
    if isinstance(report_to, str):
        report_to = [item.strip() for item in report_to.split(",")]
    if not any(str(item).lower() in {"wandb", "all"} for item in report_to):
        return

    if (not selection.physical_ids
            or len(selection.physical_ids) != len(selection.uuids)
            or len(set(selection.physical_ids)) != len(selection.physical_ids)
            or len(set(selection.uuids)) != len(selection.uuids)
            or len(selection.pci_bus_ids) != len(selection.physical_ids)
            or any(type(index) is not int or index < 0 for index in selection.physical_ids)
            or any(not _GPU_UUID.fullmatch(value) for value in selection.uuids)):
        raise RuntimeError("Monitoring requires a nonempty, unique physical GPU index/UUID/PCI selection.")
    if len({_pci_bus_key(value) for value in selection.pci_bus_ids}) != len(selection.pci_bus_ids):
        raise RuntimeError("Monitoring GPU PCI identities must be unique.")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(selection.uuids):
        raise RuntimeError("CUDA_VISIBLE_DEVICES changed after training GPU identities were resolved.")
    wandb_module = sys.modules.get("wandb")
    if wandb_module is not None and getattr(wandb_module, "run", None) is not None:
        raise RuntimeError("Configure training monitoring before the first wandb.init().")

    gpu_ids_json = json.dumps(list(selection.physical_ids))
    os.environ["WANDB_X_STATS_GPU_DEVICE_IDS"] = gpu_ids_json
    os.environ["WANDB__STATS_GPU_DEVICE_IDS"] = gpu_ids_json
    if training_args.process_index == 0:
        identities = dict(zip(selection.physical_ids, selection.uuids))
        print(f"[Monitor] Training physical GPU selection: {identities}", flush=True)
