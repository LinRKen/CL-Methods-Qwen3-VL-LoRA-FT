#!/usr/bin/env python3
"""Render manifest-backed LoRA gradient comparisons and parameter deltas on CPU."""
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
from gradient_scales import MODES, TITLES, display_mapping, matrix_statistics, matrix_difference
sys.path.insert(0, str(REPO / "qwen-vl-finetune"))
from qwenvl.train.gradient_io import HEATMAP_ROOT, sha256, write_json
from qwenvl.train.gradient_record import validate_record, validate_parameter_snapshots

VIEWS = ("comparison", "difference", "parameter-difference")


def render_record(directory, *, output_root=None, render_id=None, dpi=160,
                  name_contains=None, image_format="png", normalizations=None,
                  symlog_linthresh_ratio=1e-4, view="comparison"):
    if view not in VIEWS:
        raise ValueError("Unsupported visualization view")
    if type(dpi) is not int or dpi < 50 or dpi > 1200:
        raise ValueError("dpi must be an integer in [50, 1200]")
    if image_format not in ("png", "pdf", "svg"):
        raise ValueError("Unsupported image format")
    modes = list(normalizations) if normalizations is not None else ["shared-linear"]
    if not modes or len(modes) != len(set(modes)) or any(mode not in MODES for mode in modes):
        raise ValueError("Select one or more distinct supported normalization modes")
    display_mapping({}, modes[0], symlog_linthresh_ratio)
    root, record, gradients, gradient_paths = validate_record(directory)
    parameter_data = None
    if view == "parameter-difference":
        parameter_data = validate_parameter_snapshots(root, record)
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
        raise ValueError("Render output and source record must not overlap")
    stages = parameter_data[2] if parameter_data else gradients
    names = [name for name in sorted(stages["step1"] if parameter_data else stages["before"])
             if not name_contains or name_contains in name]
    if not names:
        raise ValueError("No parameters match the selection")
    output.mkdir(parents=True, exist_ok=False)
    quantity = "lora_parameters" if parameter_data else "gradients"
    config = {"source": str(root), "source_manifest_sha256": source_sha,
              "render_id": render_id, "dpi": dpi, "format": image_format, "view": view,
              "quantity": quantity, "name_contains": name_contains, "colormap": "RdBu_r",
              "normalizations": modes, "symlog_linthresh_ratio": symlog_linthresh_ratio,
              "normalization": TITLES[modes[0]],
              "display": "imshow nearest; source tensors unchanged; statistics in original matrix units",
              "difference_semantics": "final - after_first_optimizer_update" if parameter_data else
                                     ("after - before gradients" if view == "difference" else None)}
    (output / "render_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    manifest = {"schema": "lora-gradient-heatmap-v1", "status": "rendering",
                "configuration": config, "plots": []}
    write_json(output / "manifest.json", manifest)
    try:
        if parameter_data:
            _, snapshots, parameter_maps, parameter_paths = parameter_data
            handles = {stage: safe_open(str(parameter_paths[stage]), framework="np").__enter__()
                       for stage in ("step1", "final")}
            stage_files = parameter_paths
        else:
            handles = {stage: safe_open(str(gradient_paths[stage]), framework="np").__enter__()
                       for stage in ("before", "after")}
            stage_files = gradient_paths
        try:
            for index, name in enumerate(names):
                if parameter_data:
                    first_entry, last_entry = parameter_maps["step1"][name], parameter_maps["final"][name]
                    arrays = {"step1": handles["step1"].get_tensor(first_entry["tensor_key"]),
                              "final": handles["final"].get_tensor(last_entry["tensor_key"])}
                    stats = {stage: matrix_statistics(value) for stage, value in arrays.items()}
                    arrays = {"difference": matrix_difference(arrays["step1"], arrays["final"])}
                    stats["difference"] = matrix_statistics(arrays["difference"])
                    shape = first_entry["shape"]
                    statuses = {"step1": first_entry["status"], "final": last_entry["status"]}
                    first_step = snapshots["stages"]["step1"]["global_step"]
                    final_step = snapshots["stages"]["final"]["global_step"]
                else:
                    arrays = {stage: handles[stage].get_tensor(name)
                              if gradients[stage][name]["status"] != "missing" else None
                              for stage in ("before", "after")}
                    stats = {stage: matrix_statistics(value) for stage, value in arrays.items()}
                    if view == "difference":
                        arrays = {"difference": matrix_difference(arrays["before"], arrays["after"])}
                        stats["difference"] = matrix_statistics(arrays["difference"])
                    shape = gradients["before"][name]["shape"]
                    statuses = {stage: gradients[stage][name]["status"] for stage in ("before", "after")}
                    first_step = record["stages"]["before"]["global_step"]
                    final_step = record["stages"]["after"]["global_step"]
                variants = {}
                matrix = "A" if ".lora_A." in name else "B"
                stem = "%04d-lora_%s-%s" % (index, matrix, hashlib.sha256(name.encode()).hexdigest()[:12])
                if view != "comparison":
                    stem += "--" + view
                for mode in modes:
                    displayed, norm, mapping = display_mapping(arrays, mode, symlog_linthresh_ratio)
                    filename = stem + ("" if modes == ["shared-linear"] else "--" + mode) + "." + image_format
                    fig, axes = plt.subplots(1, len(arrays), figsize=(12, 4.8), layout="constrained")
                    axes = list(axes) if isinstance(axes, (list, tuple)) or hasattr(axes, "__len__") else [axes]
                    try:
                        for axis, stage in zip(axes, arrays):
                            value, metric = displayed[stage], stats[stage]
                            if parameter_data:
                                title = "final − step1 | step %s − %s" % (final_step, first_step)
                            elif view == "difference":
                                title = "after − before gradient | steps %s − %s" % (final_step, first_step)
                            else:
                                title = "%s | step %s | %s" % (stage, record["stages"][stage]["global_step"], statuses[stage])
                            if metric is not None:
                                symbol = "ΔW" if parameter_data else "Δg" if view == "difference" else "g"
                                title += "\nraw max|%s|=%.3e; RMS=%.3e" % (symbol, metric["max_abs"], metric["rms"])
                            axis.set_title(title, fontsize=10)
                            if value is None:
                                message = ("Difference unavailable\n(before or after gradient missing)" if view == "difference"
                                           else "No gradient observed\n(not a zero matrix)")
                                axis.text(.5, .5, message,
                                          ha="center", va="center", transform=axis.transAxes)
                            else:
                                axis.imshow(value, cmap="RdBu_r", norm=norm, aspect="auto", interpolation="nearest")
                            axis.set_xlabel("column index")
                            axis.set_ylabel("row index")
                        fig.suptitle(name + "\nshape=%s; %s" % (shape, TITLES[mode]), fontsize=8)
                        scalar = matplotlib.cm.ScalarMappable(norm=norm, cmap="RdBu_r")
                        if mode == "independent-linear":
                            label = ("ΔW / max|ΔW| (structure only)" if parameter_data else
                                     "Δg / max|Δg| (structure only)" if view == "difference" else
                                     "g / max|g| (each panel scaled separately)")
                        elif parameter_data:
                            label = "LoRA parameter delta (shared symmetric-log)" if mode == "shared-symlog" else "LoRA parameter delta (shared linear)"
                        else:
                            label = "gradient (shared symmetric-log)" if mode == "shared-symlog" else "gradient (shared linear)"
                        if parameter_data or view == "difference":
                            label = ("final − step1: " if parameter_data else "after − before: ") + label
                        fig.colorbar(scalar, ax=axes, label=label, shrink=.82, format="%.2e", ticks=mapping.get("ticks"))
                        save_options = {"pil_kwargs": {"compress_level": 3}} if image_format == "png" else {}
                        fig.savefig(output / filename, dpi=dpi, **save_options)
                    finally:
                        plt.close(fig)
                    variants[mode] = dict(mapping, file=filename, sha256=sha256(output / filename))
                primary = variants[modes[0]]
                manifest["plots"].append({"parameter": name, "file": primary["file"],
                    "sha256": primary["sha256"], "shape": shape,
                    "vmin": primary["vmin"], "vmax": primary["vmax"],
                    "actual_max_abs": primary["actual_max_abs"], "variants": variants,
                    "statistics": stats, "statuses": statuses, "view": view,
                    "quantity": quantity})
                if (index + 1) % 24 == 0 or index + 1 == len(names):
                    write_json(output / "manifest.json", manifest)
                    print("Rendered %s/%s matrices (%s modes)" % (index + 1, len(names), len(modes)), flush=True)
        finally:
            for handle in handles.values():
                handle.__exit__(None, None, None)
        if sha256(root / "manifest.json") != source_sha:
            raise ValueError("Source record changed during rendering")
        for stage, path in stage_files.items():
            expected = (parameter_data[1]["stages"][stage]["sha256"] if parameter_data
                        else record["stages"][stage]["sha256"])
            if sha256(path) != expected:
                raise ValueError("Source tensor file changed during rendering")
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
    parser.add_argument("--view", choices=VIEWS, default="comparison")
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
