#!/usr/bin/env python3
"""Render complete LoRA gradient records on CPU; never load a model or batch pickle."""
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from safetensors import safe_open
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "qwen-vl-finetune"))
from qwenvl.train.gradient_io import HEATMAP_ROOT, sha256, write_json
from qwenvl.train.gradient_record import validate_record


def render_record(directory, *, output_root=None, render_id=None, dpi=160,
                  name_contains=None, image_format="png"):
    if type(dpi) is not int or dpi < 50 or dpi > 1200:
        raise ValueError("dpi must be an integer in [50, 1200]")
    if image_format not in ("png", "pdf", "svg"):
        raise ValueError("Unsupported image format")
    root, record, stages, paths = validate_record(directory)
    source_sha = sha256(root / "manifest.json")
    output_root = Path(output_root or record.get("heatmap_root", HEATMAP_ROOT))
    if not output_root.is_absolute() or ".." in output_root.parts:
        raise ValueError("output_root must be absolute without '..'")
    run_name = record.get("configuration", {}).get("training", {}).get("run_name", "") or ""
    parts = run_name.split("/")
    if len(parts) != 3:
        parts = ["standalone", "manual", root.name]
    if any(not part or part in (".", "..") for part in parts):
        raise ValueError("Invalid record experiment/run/job identity")
    render_id = render_id or ("render-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                              + "-" + uuid.uuid4().hex[:8])
    if not render_id or render_id in (".", "..") or Path(render_id).name != render_id:
        raise ValueError("render_id must be a single safe directory name")
    output = output_root.joinpath(*parts, render_id).resolve()
    if root == output or root in output.parents or output in root.parents:
        raise ValueError("Render output and gradient source must not overlap")
    names = [name for name in sorted(stages["before"]) if not name_contains or name_contains in name]
    if not names:
        raise ValueError("No parameters match the selection")
    output.mkdir(parents=True, exist_ok=False)
    config = {"source": str(root), "source_manifest_sha256": source_sha,
              "render_id": render_id, "dpi": dpi, "format": image_format,
              "name_contains": name_contains, "colormap": "RdBu_r",
              "normalization": "shared symmetric linear range per before/after pair",
              "display": "imshow nearest; image resolution does not change source tensors"}
    (output / "render_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest = {"schema": "lora-gradient-heatmap-v1", "status": "rendering",
                "configuration": config, "plots": []}
    write_json(output / "manifest.json", manifest)
    try:
        with safe_open(str(paths["before"]), framework="np") as first, safe_open(
                str(paths["after"]), framework="np") as last:
            handles = {"before": first, "after": last}
            for index, name in enumerate(names):
                arrays = {stage: handles[stage].get_tensor(name) if stages[stage][name]["status"] != "missing"
                          else None for stage in ("before", "after")}
                peak = max([float(np.abs(value).max()) for value in arrays.values() if value is not None] or [0.])
                limit = peak if peak else 1.
                norm = Normalize(vmin=-limit, vmax=limit)
                fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
                try:
                    for axis, stage in zip(axes, ("before", "after")):
                        value, entry = arrays[stage], stages[stage][name]
                        axis.set_title("%s | step %s | %s" % (stage, record["stages"][stage]["global_step"], entry["status"]))
                        if value is None:
                            axis.text(.5, .5, "No gradient observed\n(not a zero matrix)", ha="center", va="center", transform=axis.transAxes)
                        else:
                            axis.imshow(value, cmap="RdBu_r", norm=norm, aspect="auto", interpolation="nearest")
                        axis.set_xlabel("column index")
                        axis.set_ylabel("row index")
                    fig.suptitle(name + "\nshape=%s; full signed FP32 gradients" % stages["before"][name]["shape"], fontsize=8)
                    scalar = matplotlib.cm.ScalarMappable(norm=norm, cmap="RdBu_r")
                    fig.colorbar(scalar, ax=list(axes), label="gradient (shared scale)", shrink=.85, format="%.2e")
                    matrix = "A" if ".lora_A." in name else "B"
                    filename = "%04d-lora_%s-%s.%s" % (index, matrix, hashlib.sha256(name.encode()).hexdigest()[:12], image_format)
                    fig.savefig(output / filename, dpi=dpi)
                finally:
                    plt.close(fig)
                manifest["plots"].append({"parameter": name, "file": filename,
                    "sha256": sha256(output / filename), "shape": stages["before"][name]["shape"],
                    "vmin": -limit, "vmax": limit, "actual_max_abs": peak,
                    "statuses": {stage: stages[stage][name]["status"] for stage in arrays}})
        if sha256(root / "manifest.json") != source_sha:
            raise ValueError("Gradient source changed during rendering")
        for stage in paths:
            if sha256(paths[stage]) != record["stages"][stage]["sha256"]:
                raise ValueError("Gradient tensor file changed during rendering")
        manifest["status"] = "complete"
    except Exception as error:
        manifest.update(status="failed", error="%s: %s" % (type(error).__name__, error))
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-dir", required=True)
    parser.add_argument("--output-root")
    parser.add_argument("--render-id")
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--name-contains")
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    args = parser.parse_args()
    print(render_record(args.record_dir, output_root=args.output_root, render_id=args.render_id,
                        dpi=args.dpi, name_contains=args.name_contains, image_format=args.format))


if __name__ == "__main__":
    main()
