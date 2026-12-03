"""CPU regression for same-run final-minus-step1 LoRA parameter visualization."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "qwen-vl-finetune"))
sys.path.insert(0, str(REPO / "scripts/visualization"))
sys.path.insert(0, str(REPO / "scripts/visualization/web"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gradient_visualization import synthetic_record
from qwenvl.train.gradient_io import sha256, write_json
from qwenvl.train.gradient_record import validate_record, validate_parameter_snapshots, _validate_saved_adapter_matches
from qwenvl.train.gradient_trainer import _snapshot_peft_payload
from gradient_scales import MODES, matrix_difference, matrix_statistics, display_mapping
from render_gradients import render_record
import server


def add_parameter_snapshots(root):
    root = Path(root)
    record = synthetic_record(root)
    record["configuration"]["training"].update(
        run_name="experiment/run/tune-motion", lora_parameter_record=True)
    record["final_global_step"] = 2
    snapshots = {"schema": "lora-parameter-snapshots-v1", "status": "complete",
        "semantics": "final - parameters after the first optimizer update",
        "source_run_name": "experiment/run/tune-motion", "final_global_step": 2, "stages": {}}
    names = [entry["name"] for entry in record["stages"]["before"]["parameters"]]
    shapes = {entry["name"]: entry["shape"] for entry in record["stages"]["before"]["parameters"]}
    for stage, step in (("step1", 1), ("final", 2)):
        directory = root / "parameters" / stage
        directory.mkdir(parents=True)
        values, entries = {}, []
        for index, name in enumerate(names):
            value = np.full(shapes[name], index + 0.25, dtype=np.float32)
            if stage == "final":
                value = value + np.full(shapes[name], (-1 if index % 2 else 1) * 0.5, dtype=np.float32)
            values[name] = torch.from_numpy(value.copy())
            entries.append({"name": name, "tensor_key": name, "shape": shapes[name],
                "source_dtype": "torch.float32", "dtype": "torch.float32",
                "status": "zero" if not np.any(value) else "present"})
        tensor_path = directory / "weights.safetensors"
        save_file(values, str(tensor_path), metadata={"format": "pt"})
        metadata = {"capture": "after_first_optimizer_update" if stage == "step1" else "training_end",
            "global_step": step, "file": str(tensor_path.relative_to(root)),
            "sha256": sha256(tensor_path), "parameters": entries, "adapter_config": None}
        write_json(directory / "manifest.json", metadata)
        snapshots["stages"][stage] = metadata
    record["parameter_snapshots"] = snapshots
    write_json(root / "manifest.json", record)
    return record


class ParameterDifferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.record_dir = self.root / "records" / "experiment" / "run" / "tune-motion"
        self.record_dir.mkdir(parents=True)
        self.record = add_parameter_snapshots(self.record_dir)

    def tearDown(self):
        self.temp.cleanup()

    def test_validates_complete_same_run_step1_and_final_adapters(self):
        _, record, _, _ = validate_record(self.record_dir)
        _, snapshots, maps, paths = validate_parameter_snapshots(self.record_dir, record)
        self.assertEqual(snapshots["source_run_name"], record["configuration"]["training"]["run_name"])
        self.assertEqual(snapshots["stages"]["step1"]["global_step"], 1)
        self.assertEqual(snapshots["stages"]["final"]["global_step"], record["final_global_step"])
        self.assertEqual(set(maps["step1"]), set(maps["final"]))
        self.assertGreater(len(maps["step1"]), 0)
        for stage in ("step1", "final"):
            with safe_open(str(paths[stage]), framework="np") as handle:
                self.assertEqual(set(handle.keys()), {entry["tensor_key"] for entry in maps[stage].values()})

    def test_peft_snapshot_uses_loadable_keys_and_final_adapter_config(self):
        from peft import LoraConfig, get_peft_model
        from torch import nn

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(4, 4, bias=False)

            def forward(self, value):
                return self.q_proj(value)

        model = get_peft_model(TinyModel(), LoraConfig(
            target_modules=["q_proj"], r=2, lora_alpha=2, task_type="FEATURE_EXTRACTION"))
        tensors = {name: parameter.detach().float().cpu().clone()
                   for name, parameter in model.named_parameters()
                   if parameter.requires_grad and (".lora_A." in name or ".lora_B." in name)}
        entries = [{"name": name} for name in tensors]
        payload, snapshot_config = _snapshot_peft_payload(model, tensors, entries)
        expected_keys = {entry["name"].replace(".default.", ".") for entry in entries}
        self.assertEqual(set(payload), expected_keys)
        self.assertTrue(snapshot_config.inference_mode)

        snapshot_dir = self.root / "peft-snapshot"
        adapter_dir = self.root / "peft-final-adapter"
        snapshot_dir.mkdir()
        snapshot_config.save_pretrained(str(snapshot_dir))
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        self.assertEqual(json.loads((snapshot_dir / "adapter_config.json").read_text()),
                         json.loads((adapter_dir / "adapter_config.json").read_text()))
        saved_adapter = load_file(str(adapter_dir / "adapter_model.safetensors"))
        self.assertEqual(set(saved_adapter), expected_keys)
        for key, expected in payload.items():
            torch.testing.assert_close(saved_adapter[key], expected, rtol=0, atol=0)

    def test_final_snapshot_must_equal_the_saved_adapter(self):
        from peft import LoraConfig
        snapshot = self.root / "saved-snapshot"
        adapter = self.root / "saved-adapter"
        snapshot.mkdir()
        adapter.mkdir()
        config = LoraConfig(target_modules=["q_proj"], r=2, lora_alpha=2, inference_mode=True)
        config.save_pretrained(str(snapshot))
        config.save_pretrained(str(adapter))
        name = "base_model.model.q_proj.lora_A.default.weight"
        key = name.replace(".default.", ".")
        values = {key: torch.arange(8, dtype=torch.float32).reshape(2, 4)}
        save_file(values, str(snapshot / "adapter_model.safetensors"))
        save_file(values, str(adapter / "adapter_model.safetensors"))
        data = (snapshot, {"stages": {"final": {"adapter_config": {
                    "file": "adapter_config.json", "sha256": sha256(snapshot / "adapter_config.json")}}}},
                {"final": {name: {"tensor_key": key}}},
                {"final": snapshot / "adapter_model.safetensors"})
        _validate_saved_adapter_matches(data, adapter)
        save_file({key: values[key].to(torch.bfloat16)}, str(adapter / "adapter_model.safetensors"))
        _validate_saved_adapter_matches(data, adapter)
        save_file({key: values[key].to(torch.bfloat16) + 1}, str(adapter / "adapter_model.safetensors"))
        with self.assertRaisesRegex(ValueError, "Saved adapter differs"):
            _validate_saved_adapter_matches(data, adapter)
        save_file(values, str(adapter / "adapter_model.safetensors"))
        changed_config = json.loads((adapter / "adapter_config.json").read_text())
        changed_config["lora_alpha"] = 7
        (adapter / "adapter_config.json").write_text(json.dumps(changed_config))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            _validate_saved_adapter_matches(data, adapter)

    def test_parameter_delta_is_raw_final_minus_step1_before_scaling(self):
        _, _, maps, paths = validate_parameter_snapshots(self.record_dir, self.record)
        with safe_open(str(paths["step1"]), framework="np") as first, safe_open(str(paths["final"]), framework="np") as last:
            for name in maps["step1"]:
                delta = matrix_difference(first.get_tensor(maps["step1"][name]["tensor_key"]),
                                          last.get_tensor(maps["final"][name]["tensor_key"]))
                np.testing.assert_array_equal(delta, np.full(delta.shape, (-1 if list(maps["step1"]).index(name) % 2 else 1) * .5, dtype=np.float32))
                for mode in MODES:
                    shown, norm, metadata = display_mapping({"difference": delta}, mode)
                    self.assertEqual(metadata["actual_max_abs"], .5)
                    if mode == "independent-linear":
                        np.testing.assert_array_equal(shown["difference"], delta / .5)
                    else:
                        np.testing.assert_array_equal(shown["difference"], delta)

    def test_renders_parameter_difference_all_three_modes_and_same_source_catalog(self):
        comparison = render_record(self.record_dir, output_root=self.root / "render-comparison",
            render_id="render", normalizations=MODES, dpi=80, view="comparison")
        parameter = render_record(self.record_dir, output_root=self.root / "render-parameter",
            render_id="render", normalizations=MODES, dpi=80, view="parameter-difference")
        parameter_manifest = json.loads((parameter / "manifest.json").read_text())
        self.assertEqual(parameter_manifest["configuration"]["quantity"], "lora_parameters")
        self.assertEqual(parameter_manifest["configuration"]["difference_semantics"], "final - after_first_optimizer_update")
        self.assertEqual(len(parameter_manifest["plots"]), len(self.record["stages"]["before"]["parameters"]))
        for plot in parameter_manifest["plots"]:
            self.assertEqual(set(plot["variants"]), set(MODES))
            self.assertIn("difference", plot["statistics"])
            for variant in plot["variants"].values():
                image = parameter / variant["file"]
                self.assertTrue(image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual(sha256(image), variant["sha256"])
        comparison_run = self.root / "comparison" / "experiment" / "run"
        parameter_run = self.root / "parameter" / "experiment" / "run"
        shutil.copytree(comparison, comparison_run / "tune-motion" / "render")
        shutil.copytree(parameter, parameter_run / "tune-motion" / "render")
        catalog, images, manifests = server.load_catalog(comparison_run, parameter_run)
        self.assertEqual([item["id"] for item in catalog["views"]], ["comparison", "parameter-difference"])
        self.assertEqual(len(catalog["normalizations"]), 3)
        self.assertEqual(catalog["image_count"], catalog["plot_count"] * 6)
        self.assertIn("parameter-difference/motion", manifests)
        for plot in catalog["plots"]:
            self.assertEqual(set(plot["parameter_differences"]), set(MODES))
            for variant in plot["parameter_differences"].values():
                self.assertIn(variant["url"], images)
                self.assertIn("/images/parameters/", variant["url"])

    def test_rejects_mixed_sources_and_legacy_gradient_delta_as_parameter_delta(self):
        comparison = render_record(self.record_dir, output_root=self.root / "render-comparison",
            render_id="render", normalizations=MODES, dpi=80)
        parameter = render_record(self.record_dir, output_root=self.root / "render-parameter",
            render_id="render", normalizations=MODES, dpi=80, view="parameter-difference")
        comparison_run = self.root / "comparison" / "experiment" / "run"
        parameter_run = self.root / "parameter" / "experiment" / "run"
        shutil.copytree(comparison, comparison_run / "tune-motion" / "render")
        shutil.copytree(parameter, parameter_run / "tune-motion" / "render")
        manifest_path = parameter_run / "tune-motion" / "render" / "manifest.json"
        original = manifest_path.read_text()
        data = json.loads(original)
        data["configuration"]["source_manifest_sha256"] = "different-run"
        manifest_path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            server.load_catalog(comparison_run, parameter_run)
        manifest_path.write_text(original)
        legacy = render_record(self.record_dir, output_root=self.root / "render-legacy-gradient-delta",
            render_id="render", normalizations=MODES, dpi=80, view="difference")
        legacy_run = self.root / "legacy-gradient-delta" / "experiment" / "run"
        shutil.copytree(legacy, legacy_run / "tune-motion" / "render")
        with self.assertRaisesRegex(ValueError, "Unexpected render quantity/view"):
            server.load_catalog(comparison_run, legacy_run)

    def test_rejects_step_or_run_identity_mismatch_and_snapshot_tampering(self):
        original = json.loads((self.record_dir / "manifest.json").read_text())
        for mutate in (
            lambda value: value["parameter_snapshots"].update(source_run_name="other/run/job"),
            lambda value: value["parameter_snapshots"]["stages"]["step1"].update(global_step=0),
            lambda value: value["parameter_snapshots"]["stages"].pop("final"),
        ):
            value = json.loads(json.dumps(original))
            mutate(value)
            write_json(self.record_dir / "manifest.json", value)
            with self.assertRaises(ValueError):
                validate_record(self.record_dir)
        write_json(self.record_dir / "manifest.json", original)
        tensor = self.record_dir / original["parameter_snapshots"]["stages"]["final"]["file"]
        with tensor.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaises(ValueError):
            validate_record(self.record_dir)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    raise SystemExit(0 if result.wasSuccessful() else 1)
