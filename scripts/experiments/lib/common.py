"""Small JSON/filesystem helpers; never import CUDA or model libraries."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

SCHEMA_VERSION = 1
STAGES = ("tune", "infer", "eval")
TASKS = ("motion", "hypo", "pattern", "nav", "view", "geo")


def validate_physical_gpu_group(group):
    """Validate explicit physical indices without imposing a host-specific allowlist."""
    if (not isinstance(group, list) or not group
            or any(type(index) is not int or index < 0 for index in group)):
        raise ValueError("GPU groups must be non-empty lists of nonnegative physical GPU indices")
    if len(set(group)) != len(group):
        raise ValueError("A physical GPU index cannot appear twice in one group")
    return list(group)


def validate_physical_gpu_groups(groups):
    """Validate configured groups and prevent duplicate or overlapping assignments."""
    if not isinstance(groups, list) or not groups:
        raise ValueError("At least one physical GPU group must be configured")
    seen = set()
    validated = []
    for group in groups:
        group = validate_physical_gpu_group(group)
        overlap = seen.intersection(group)
        if overlap:
            raise ValueError("Physical GPU groups overlap: {}".format(sorted(overlap)))
        seen.update(group)
        validated.append(group)
    return validated


_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", re.IGNORECASE)
_GPU_INDEX = re.compile(r"(?:0|[1-9][0-9]*)")


def gpu_resource_lock_path(physical_index, lock_root="/tmp/qwen3vl-lora-tune-locks"):
    """Return the shared lock path keyed by the configured physical GPU index."""
    if type(physical_index) is not int or physical_index < 0:
        raise ValueError("A GPU resource lock requires a nonnegative physical index")
    return Path(lock_root) / "physical-{}.lock".format(physical_index)


def _pci_bus_key(value):
    parts = str(value).strip().lower().replace(".", ":").split(":")
    if len(parts) != 4 or any(not re.fullmatch(r"[0-9a-fA-F]+", part) for part in parts):
        raise ValueError("Invalid PCI bus identity: {}".format(value))
    try:
        domain, bus, device, function = (int(part, 16) for part in parts)
    except ValueError as error:
        raise ValueError("Invalid PCI bus identity: {}".format(value)) from error
    if not (0 <= domain <= 0xFFFFFFFF and 0 <= bus <= 0xFF and 0 <= device <= 0x1F and 0 <= function <= 7):
        raise ValueError("Invalid PCI bus identity: {}".format(value))
    return domain, bus, device, function


def parse_gpu_identity_query(query_output):
    """Parse the complete nvidia-smi identity listing and verify PCI device order."""
    rows = []
    for line in query_output.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if (len(parts) != 3 or not parts[0].isdecimal()
                or str(int(parts[0])) != parts[0] or not _GPU_UUID.fullmatch(parts[1])):
            raise ValueError("Invalid physical GPU identity query result")
        _pci_bus_key(parts[2])
        rows.append({"physical_index": int(parts[0]), "uuid": parts[1], "pci_bus_id": parts[2]})
    if (not rows
            or len({row["physical_index"] for row in rows}) != len(rows)
            or len({row["uuid"].lower() for row in rows}) != len(rows)
            or len({_pci_bus_key(row["pci_bus_id"]) for row in rows}) != len(rows)):
        raise ValueError("Physical GPU identities must be present and unique")
    ordered = sorted(rows, key=lambda row: _pci_bus_key(row["pci_bus_id"]))
    if [row["physical_index"] for row in ordered] != list(range(len(rows))):
        raise ValueError("Physical GPU indices differ from CUDA PCI ordering")
    return {row["physical_index"]: row for row in rows}


def resolve_gpu_selection(selection, query_output):
    """Resolve explicit physical indices or full GPU UUIDs without host allowlists."""
    if isinstance(selection, str):
        tokens = [item.strip() for item in selection.split(",")]
    elif isinstance(selection, (list, tuple)):
        tokens = []
        for item in selection:
            if type(item) is int and item >= 0:
                tokens.append(str(item))
            elif isinstance(item, str):
                tokens.append(item.strip())
            else:
                raise ValueError("GPU selection must contain physical indices or full GPU UUIDs")
    else:
        raise ValueError("GPU selection must be an explicit list or comma-separated string")
    if (not tokens or any(not token for token in tokens)
            or any(not _GPU_INDEX.fullmatch(token)
                   and not _GPU_UUID.fullmatch(token) for token in tokens)):
        raise ValueError("GPU selection must contain nonnegative physical indices or full GPU UUIDs")
    normalized = [token.lower() if token.startswith("GPU-") else token for token in tokens]
    if len(set(normalized)) != len(normalized):
        raise ValueError("GPU selection contains duplicate devices")

    identities = parse_gpu_identity_query(query_output)
    by_uuid = {row["uuid"].lower(): index for index, row in identities.items()}
    physical_ids = []
    for token in tokens:
        index = int(token) if token.isdecimal() else by_uuid.get(token.lower())
        if index is None or index not in identities:
            raise ValueError("A selected physical GPU identity is absent")
        physical_ids.append(index)
    if len(set(physical_ids)) != len(physical_ids):
        raise ValueError("GPU selection resolves to duplicate physical devices")
    return {
        "physical_ids": physical_ids,
        "uuids": [identities[index]["uuid"] for index in physical_ids],
        "pci_bus_ids": [identities[index]["pci_bus_id"] for index in physical_ids],
    }


def gpu_identity_for_group(group, query_output):
    """Resolve configured physical indices to UUID/PCI identities."""
    group = validate_physical_gpu_group(group)
    return resolve_gpu_selection(group, query_output)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def require_id(value):
    if (not isinstance(value, str) or value in (".", "..")
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", value)):
        raise ValueError("ID must be 1-96 letters, digits, dots, underscores or hyphens")
    return value


def new_id(prefix):
    require_id(prefix)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return require_id("{}-{}-{}".format(prefix[:60], stamp, uuid.uuid4().hex[:8]))


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: {}".format(key))
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Non-finite JSON value: {}".format(value))


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".{}-".format(path.name), delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def record_lock(directory):
    """Serialize record updates on the local POSIX filesystem, not GPU jobs."""
    with (Path(directory) / ".record.lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
