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
from safetensors import safe_open
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gradient_scales import MODES, TITLES, display_mapping, gradient_statistics, gradient_difference
sys.path.insert(0, str(REPO / "qwen-vl-finetune"))
from qwenvl.train.gradient_io import HEATMAP_ROOT, sha256, write_json
from qwenvl.train.gradient_record import validate_record


def render_record(directory, *, output_root=None, render_id=None, dpi=160,
                  name_contains=None, image_format="png", normalizations=None,
                  symlog_linthresh_ratio=1e-4, view="comparison"):
    if view not in ("comparison", "difference"):
        raise ValueError("Unsupported gradient view")
    if type(dpi) is not int or dpi < 50 or dpi > 1200:
        raise ValueError("dpi must be an integer in [50, 1200]")
    if image_format not in ("png", "pdf", "svg"):
        raise ValueError("Unsupported image format")
    modes = list(normalizations) if normalizations is not None else ["shared-linear"]
    if not modes or len(modes) != len(set(modes)) or any(mode not in MODES for mode in modes):
        raise ValueError("Select one or more distinct supported normalization modes")
    display_mapping({}, modes[0], symlog_linthresh_ratio)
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
              "render_id": render_id, "dpi": dpi, "format": image_format, "view": view,
              "name_contains": name_contains, "colormap": "RdBu_r",
              "normalizations": modes, "symlog_linthresh_ratio": symlog_linthresh_ratio,
              "normalization": TITLES[modes[0]],
              "display": "imshow nearest; source tensors unchanged; statistics in original gradient units"}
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
                statistics = {stage: gradient_statistics(value) for stage, value in arrays.items()}
                if view == "difference":
                    arrays = {"difference": gradient_difference(arrays["before"], arrays["after"])}
                    statistics["difference"] = gradient_statistics(arrays["difference"])
                variants = {}
                matrix = "A" if ".lora_A." in name else "B"
                stem = "%04d-lora_%s-%s" % (index, matrix, hashlib.sha256(name.encode()).hexdigest()[:12])
                if view == "difference":
                    stem += "--difference"
                for mode in modes:
                    displayed, norm, mapping = display_mapping(arrays, mode, symlog_linthresh_ratio)
                    filename = stem + ("" if modes == ["shared-linear"] else "--" + mode) + "." + image_format
                    fig, axes = plt.subplots(1, len(arrays), figsize=(12, 4.8), layout="constrained")
                    axes = list(axes) if view == "comparison" else [axes]
                    try:
                        for axis, stage in zip(axes, arrays):
                            value, stats = displayed[stage], statistics[stage]
                            if view == "difference":
                                title = "after - before | steps %s - %s" % (
                                    record["stages"]["after"]["global_step"], record["stages"]["before"]["global_step"])
                            else:
                                title = "%s | step %s | %s" % (stage, record["stages"][stage]["global_step"], stages[stage][name]["status"])
                            if stats is not None:
                                title += "\nraw max|g|=%.3e; RMS=%.3e" % (stats["max_abs"], stats["rms"])
                            axis.set_title(title, fontsize=10)
                            if value is None:
                                axis.text(.5, .5, ("Difference unavailable\n(before or after gradient missing)" if view == "difference" else "No gradient observed\n(not a zero matrix)"), ha="center", va="center", transform=axis.transAxes)
                            else:
                                axis.imshow(value, cmap="RdBu_r", norm=norm, aspect="auto", interpolation="nearest")
                            axis.set_xlabel("column index")
                            axis.set_ylabel("row index")
                        fig.suptitle(name + "\nshape=%s; %s" % (stages["before"][name]["shape"], TITLES[mode]), fontsize=8)
                        scalar = matplotlib.cm.ScalarMappable(norm=norm, cmap="RdBu_r")
                        label = {"shared-linear": "gradient (shared linear)",
                                 "shared-symlog": "gradient (shared symlog; threshold %.2e)" % (mapping["linthresh"] or 0),
                                 "independent-linear": "g / max|g| (each panel scaled separately)"}[mode]
                        if view == "difference" and mode == "independent-linear":
                            label = "delta / max|delta| (difference normalized)"
                        fig.colorbar(scalar, ax=list(axes), label=("after - before: " + label if view == "difference" else label), shrink=.82, format="%.2e", ticks=mapping.get("ticks"))
                        save_options = {"pil_kwargs": {"compress_level": 3}} if image_format == "png" else {}
                        fig.savefig(output / filename, dpi=dpi, **save_options)
                    finally:
                        plt.close(fig)
                    variants[mode] = dict(mapping, file=filename, sha256=sha256(output / filename))
                primary = variants[modes[0]]
                manifest["plots"].append({"parameter": name, "file": primary["file"],
                    "sha256": primary["sha256"], "shape": stages["before"][name]["shape"],
                    "vmin": primary["vmin"], "vmax": primary["vmax"],
                    "actual_max_abs": primary["actual_max_abs"], "variants": variants,
                    "statistics": statistics,
                    "statuses": {stage: stages[stage][name]["status"] for stage in ("before", "after")},
                    "view": view})
                if (index + 1) % 24 == 0 or index + 1 == len(names):
                    write_json(output / "manifest.json", manifest)
                    print("Rendered %s/%s parameters (%s modes)" % (index + 1, len(names), len(modes)), flush=True)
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
    parser.add_argument("--view", choices=("comparison", "difference"), default="comparison")
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--normalization", nargs="+", choices=MODES)
    group.add_argument("--all-normalizations", action="store_true")
    parser.add_argument("--symlog-linthresh-ratio", type=float, default=1e-4)
    args = parser.parse_args()
    print(render_record(args.record_dir, output_root=args.output_root, render_id=args.render_id,
                        dpi=args.dpi, name_contains=args.name_contains, image_format=args.format,
                        normalizations=MODES if args.all_normalizations else args.normalization,
                        symlog_linthresh_ratio=args.symlog_linthresh_ratio, view=args.view))


if __name__ == "__main__":
    main()
