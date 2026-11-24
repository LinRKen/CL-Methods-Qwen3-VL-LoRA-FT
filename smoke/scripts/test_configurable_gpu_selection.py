"""CPU-only regression coverage for explicit, host-agnostic GPU selection."""
import ast
import argparse
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(ROOT / "qwen-vl-finetune"))

from lib import (common, config, eval_orchestrator, eval_worker, infer_executor,
                 infer_orchestrator, infer_worker, tune_executor)
from qwenvl.train import wandb_utils


def synthetic_inventory(count=8):
    rows = []
    for index in range(count):
        uuid = "GPU-{:08x}-1111-2222-3333-444444444444".format(index)
        pci = "00000000:{:02x}:00.0".format(index + 1)
        rows.append((index, uuid, pci))
    return "\n".join("{}, {}, {}".format(*row) for row in rows) + "\n", rows


def load_standalone_validator(relative_path, function_name):
    source_path = ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = next(node for node in tree.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == function_name)
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {"argparse": argparse, "math": __import__("math"), "os": os,
                 "re": __import__("re"), "subprocess": __import__("subprocess"),
                 "_GPU_UUID": __import__("re").compile(
                     r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"),
                 "_GPU_INDEX": __import__("re").compile(r"(?:0|[1-9][0-9]*)")}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace[function_name]


class FakeNVML:
    class NVMLError(Exception):
        pass

    def __init__(self, rows, *, wrong_index_for=None):
        self.rows = rows
        self.wrong_index_for = wrong_index_for
        self.initialized = 0
        self.shutdowns = 0

    def nvmlInit(self):
        self.initialized += 1

    def nvmlShutdown(self):
        self.shutdowns += 1

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetHandleByUUID(self, uuid):
        for index, item_uuid, _ in self.rows:
            if item_uuid.lower() == uuid.lower():
                return index
        raise self.NVMLError("unknown UUID")

    def nvmlDeviceGetIndex(self, handle):
        if handle == self.wrong_index_for:
            return handle - 1
        return handle

    def nvmlDeviceGetUUID(self, handle):
        return self.rows[handle][1].encode("ascii")

    def nvmlDeviceGetPciInfo(self, handle):
        return types.SimpleNamespace(busId=self.rows[handle][2].encode("ascii"))


class ConfigurableGPUSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.query, cls.rows = synthetic_inventory()

    def test_group_validation_accepts_explicit_high_indices_and_zero(self):
        self.assertEqual(common.validate_physical_gpu_groups([[6, 7]]), [[6, 7]])
        self.assertEqual(common.validate_physical_gpu_groups([[0]]), [[0]])
        config._check_leaf([[6, 7]], "gpu_groups", "infer.run.gpu_groups")
        with self.assertRaises(config.ConfigError):
            config._check_leaf([[6, 7], [7]], "gpu_groups", "infer.run.gpu_groups")

    def test_group_validation_rejects_bad_or_overlapping_assignments(self):
        for value in ([], [[]], [[-1]], [[True]], [["6"]], [[6, 6]], [[6], [6]]):
            with self.subTest(value=value), self.assertRaises((ValueError, config.ConfigError)):
                common.validate_physical_gpu_groups(value)

    def test_stage_planners_accept_6_7_only_with_matching_tensor_parallel(self):
        infer = {"infer": {"run": {"gpu_groups": [[6, 7]]},
                           "params": {"tensor_parallel_size": 2}}}
        evaluation = {"eval": {"run": {"gpu_groups": [[6, 7]]},
                               "params": {"tensor_parallel_size": 2}}}
        self.assertEqual(infer_orchestrator._resources(infer, "job"),
                         [{"group_index": 0, "physical_gpu_ids": [6, 7]}])
        self.assertEqual(eval_orchestrator._resources(evaluation),
                         [{"group_index": 0, "physical_gpu_ids": [6, 7]}])
        infer["infer"]["params"]["tensor_parallel_size"] = 1
        with self.assertRaisesRegex(ValueError, "tensor_parallel_size"):
            infer_orchestrator._resources(infer, "job")

    def test_tune_executor_uses_resolved_physical_identity_and_monitor_filter(self):
        config_value = {"tune": {"run": {"python": "/fake/python"}},
                        "experiment": {"repo_root": "/fake/repo"}}
        identity = {"physical_ids": [6, 7],
                    "uuids": [self.rows[6][1], self.rows[7][1]],
                    "pci_bus_ids": [self.rows[6][2], self.rows[7][2]]}
        result = types.SimpleNamespace(stdout=__import__("json").dumps(identity))
        env = {"CUDA_VISIBLE_DEVICES": "6,7"}
        with mock.patch.object(tune_executor.subprocess, "run", return_value=result):
            resolved = tune_executor._gpu_identity(config_value, env, [6, 7])
        self.assertEqual(resolved, identity)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], ",".join(identity["uuids"]))
        self.assertEqual(env["WANDB_X_STATS_GPU_DEVICE_IDS"], "[6, 7]")
        self.assertEqual(env["WANDB__STATS_GPU_DEVICE_IDS"], "[6, 7]")

    def test_infer_worker_accepts_6_7_and_rejects_changed_identity(self):
        import json
        identity = common.gpu_identity_for_group([6, 7], self.query)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output"
            output.mkdir()
            annotation = root / "annotation.json"
            annotation.write_text("[]", encoding="utf-8")
            task = {"task": "motion", "dataset": "cosine_motion_test",
                    "output_path": str(output / "predictions" / "motion.jsonl"),
                    "annotation_path": str(annotation),
                    "annotation_sha256": common.sha256_file(annotation)}
            request = {"schema_version": 1, "physical_gpu_ids": [6, 7],
                       "params": {"tensor_parallel_size": 2}, "gpu_identity": identity,
                       "output_dir": str(output), "tasks": [task],
                       "lineage": {"reusable_predictions": {}}, "model_loads": 1}
            request["request_fingerprint"] = common.fingerprint(request)
            request_path = root / "request.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            env = {"CUDA_VISIBLE_DEVICES": "6,7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(infer_worker.subprocess, "run",
                                   return_value=types.SimpleNamespace(stdout=self.query)):
                checked = infer_worker._request(request_path)
                self.assertEqual(checked["physical_gpu_ids"], [6, 7])
            changed = list(self.rows)
            changed[6] = (6, "GPU-abcdefab-1111-2222-3333-444444444444", self.rows[6][2])
            changed_query = "\n".join("{}, {}, {}".format(*row) for row in changed) + "\n"
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(infer_worker.subprocess, "run",
                                   return_value=types.SimpleNamespace(stdout=changed_query)):
                with self.assertRaisesRegex(ValueError, "identity changed"):
                    infer_worker._request(request_path)

    def test_eval_worker_checks_selected_device_identity_before_loading(self):
        import json
        identity = common.gpu_identity_for_group([6, 7], self.query)
        validator = load_standalone_validator("evaluation/COSINE/eval_cosine.py", "verify_gpu_selection")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output"
            output.mkdir()
            pair_id = "infer-job--motion"
            pair = {"pair_id": pair_id, "prediction_job": "infer-job", "task": "motion",
                    "dataset": "cosine_motion_test", "output_dir": str(output / "pairs" / pair_id),
                    "prediction_role": "prediction-motion", "prediction_fingerprint": "prediction-hash",
                    "annotation_fingerprint": "annotation-hash", "reused_evaluation": None}
            request = {"schema_version": 1, "repo_root": str(root),
                       "params": {"tensor_parallel_size": 2}, "physical_gpu_ids": [6, 7],
                       "gpu_identity": identity, "output_dir": str(output), "model_loads": 1,
                       "pairs": [pair], "lineage": {"scoring_pairs": [pair]},
                       "input_fingerprints": {"prediction-motion": "prediction-hash",
                                               "annotation-motion-test": "annotation-hash"}}
            request["request_fingerprint"] = common.fingerprint(request)
            request_path = root / "request.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            env = {"CUDA_VISIBLE_DEVICES": "6,7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
            legacy = types.SimpleNamespace(verify_gpu_selection=validator)
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(eval_worker, "_check_sources"), \
                 mock.patch.object(eval_worker, "_legacy", return_value=legacy), \
                 mock.patch("subprocess.run", return_value=types.SimpleNamespace(stdout=self.query)), \
                 contextlib.redirect_stdout(io.StringIO()):
                checked = eval_worker._request(request_path)
            self.assertEqual(checked["physical_gpu_ids"], [6, 7])

    def test_worker_environment_and_resource_locks_keep_physical_ids(self):
        env = infer_executor._environment([6, 7])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "6,7")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(common.gpu_resource_lock_path(6, temp), Path(temp) / "physical-6.lock")
            self.assertEqual(common.gpu_resource_lock_path(7, temp), Path(temp) / "physical-7.lock")
        with self.assertRaises(ValueError):
            common.gpu_resource_lock_path(True)

    def test_identity_parser_resolves_indices_and_uuid_aliases(self):
        resolved = common.gpu_identity_for_group([6, 7], self.query)
        self.assertEqual(resolved["physical_ids"], [6, 7])
        self.assertEqual(resolved["uuids"], [self.rows[6][1], self.rows[7][1]])
        self.assertEqual(resolved["pci_bus_ids"], [self.rows[6][2], self.rows[7][2]])
        self.assertEqual(common.resolve_gpu_selection(["GPU-" + self.rows[7][1][4:].lower()], self.query)["physical_ids"], [7])
        self.assertEqual(common.resolve_gpu_selection([0], self.query)["physical_ids"], [0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            common.resolve_gpu_selection([6, self.rows[6][1]], self.query)
        with self.assertRaisesRegex(ValueError, "absent"):
            common.resolve_gpu_selection([8], self.query)
        malformed = self.query.replace(self.rows[6][2], "00000000:-1:00.0")
        with self.assertRaisesRegex(ValueError, "PCI"):
            common.parse_gpu_identity_query(malformed)

    def test_standalone_infer_and_eval_accept_selected_physical_6_7(self):
        cases = (
            ("qwen-vl-finetune/qwenvl/infer/infer_cosine.py", "validate_runtime",
             argparse.Namespace(batch_size=1, tensor_parallel_size=2, max_new_tokens=8,
                                 max_model_len=16, temperature=0.7, top_p=0.9,
                                 gpu_memory_utilization=0.8)),
            ("evaluation/COSINE/eval_cosine.py", "verify_gpu_selection",
             argparse.Namespace(tensor_parallel_size=2)),
        )
        result = types.SimpleNamespace(stdout=self.query)
        for path, function_name, args in cases:
            with self.subTest(entry=path):
                validator = load_standalone_validator(path, function_name)
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6,7"}), \
                     mock.patch("subprocess.run", return_value=result) as run, \
                     contextlib.redirect_stdout(io.StringIO()):
                    value = validator(args)
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6,7")
                    self.assertEqual(run.call_args.args[0][0], "nvidia-smi")
                    if value is not None:
                        self.assertEqual([item["physical_index"] for item in value], [6, 7])

    def test_standalone_entrypoints_do_not_reserve_gpu_zero(self):
        validator = load_standalone_validator(
            "evaluation/COSINE/eval_cosine.py", "verify_gpu_selection")
        args = argparse.Namespace(tensor_parallel_size=1)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
             mock.patch("subprocess.run", return_value=types.SimpleNamespace(stdout=self.query)), \
             contextlib.redirect_stdout(io.StringIO()):
            devices = validator(args)
        self.assertEqual(devices[0]["physical_index"], 0)

    def test_standalone_entrypoints_accept_uuid_and_reject_missing_devices(self):
        cases = (
            ("qwen-vl-finetune/qwenvl/infer/infer_cosine.py", "validate_runtime",
             argparse.Namespace(batch_size=1, tensor_parallel_size=1, max_new_tokens=8,
                                 max_model_len=16, temperature=0.7, top_p=0.9,
                                 gpu_memory_utilization=0.8)),
            ("evaluation/COSINE/eval_cosine.py", "verify_gpu_selection",
             argparse.Namespace(tensor_parallel_size=1)),
        )
        result = types.SimpleNamespace(stdout=self.query)
        for path, function_name, args in cases:
            validator = load_standalone_validator(path, function_name)
            with self.subTest(entry=path, selection="uuid"):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": self.rows[6][1]}), \
                     mock.patch("subprocess.run", return_value=result), \
                     contextlib.redirect_stdout(io.StringIO()):
                    value = validator(args)
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6")
                    if value is not None:
                        self.assertEqual(value[0]["uuid"], self.rows[6][1])
            with self.subTest(entry=path, selection="missing"):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "8"}), \
                     mock.patch("subprocess.run", return_value=result), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "missing or duplicated"):
                        validator(args)
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "8")
            malformed = self.query.replace(self.rows[4][2], "00000000:-1:00.0")
            with self.subTest(entry=path, selection="malformed-pci"):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6"}), \
                     mock.patch("subprocess.run", return_value=types.SimpleNamespace(stdout=malformed)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "PCI"):
                        validator(args)

    def test_training_selection_uses_only_requested_nvml_identities(self):
        fake = FakeNVML(self.rows)
        with mock.patch.dict(sys.modules, {"pynvml": fake}), \
             mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6,7"}):
            selection = wandb_utils.prepare_training_gpu_selection()
            self.assertEqual(selection.physical_ids, (6, 7))
            self.assertEqual(selection.uuids, (self.rows[6][1], self.rows[7][1]))
            self.assertEqual(selection.pci_bus_ids, (self.rows[6][2], self.rows[7][2]))
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], ",".join(selection.uuids))
        self.assertEqual(fake.initialized, 1)
        self.assertEqual(fake.shutdowns, 1)

    def test_training_monitor_filter_follows_the_resolved_selection(self):
        selection = wandb_utils.TrainingGPUSelection(
            (6, 7), (self.rows[6][1], self.rows[7][1]), (self.rows[6][2], self.rows[7][2]))
        args = types.SimpleNamespace(report_to=["wandb"], process_index=1)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ",".join(selection.uuids)}):
            wandb_utils.configure_wandb_gpu_monitoring(args, selection)
            self.assertEqual(os.environ["WANDB_X_STATS_GPU_DEVICE_IDS"], "[6, 7]")
            self.assertEqual(os.environ["WANDB__STATS_GPU_DEVICE_IDS"], "[6, 7]")

    def test_training_nvml_mismatch_fails_without_fallback(self):
        fake = FakeNVML(self.rows, wrong_index_for=6)
        with mock.patch.dict(sys.modules, {"pynvml": fake}), \
             mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6"}):
            with self.assertRaisesRegex(RuntimeError, "refusing to initialize CUDA"):
                wandb_utils.prepare_training_gpu_selection()
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "6")
        self.assertEqual(fake.shutdowns, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
