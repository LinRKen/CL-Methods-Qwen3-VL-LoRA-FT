"""Observe the native Trainer backward; replay it without any optimizer step.

DeepSpeed/Accelerate call engine.step *inside* accelerator.backward. The initial
capture therefore wraps engine.step, not Trainer's pre-optimizer callback.
"""
from contextlib import nullcontext
import copy
import importlib.metadata
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from transformers import Trainer, TrainerCallback
import yaml

from .gradient_batch import (METADATA, EffectiveBatchCache, IdentityCollator,
                             cpu_copy, rng_state, restore_rng)
from .gradient_init import lora_parameters
from .gradient_io import SCHEMA, provenance, record_directory, sha256, write_json
from .gradient_state import digest_state, ModelReplayState, ZeroReplayState


def _snapshot_peft_payload(model, tensors, entries):
    """Normalize full LoRA tensors and config to the loadable PEFT adapter format."""
    configurations = getattr(model, "peft_config", None)
    if configurations is None:
        for entry in entries:
            entry["tensor_key"] = entry["name"]
        return tensors, None
    if set(configurations) != {"default"}:
        raise ValueError("Parameter snapshots currently require the default LoRA adapter only")
    from peft import get_peft_model_state_dict
    saved = get_peft_model_state_dict(model, state_dict=tensors, adapter_name="default")
    expected = set()
    for entry in entries:
        key = entry["name"].replace(".default.", ".")
        if key not in saved:
            raise ValueError("PEFT snapshot key mismatch: " + key)
        entry["tensor_key"] = key
        expected.add(key)
    if set(saved) != expected:
        raise ValueError("Snapshot must contain only complete LoRA A/B weights")
    # PeftModel.save_pretrained serializes inference_mode=True. Keep the live
    # training config untouched while making each snapshot independently loadable.
    adapter_config = copy.deepcopy(configurations["default"])
    adapter_config.inference_mode = True
    return saved, adapter_config


class _FirstParameterUpdateCallback(TrainerCallback):
    """Capture full LoRA A/B matrices after the first completed optimizer update."""
    def __init__(self, trainer):
        self.trainer = trainer
        self.captured = False

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step != 0:
            raise ValueError("Parameter snapshots require a fresh task, not checkpoint resume")
        self.captured = False
        engine = self.trainer._engine()
        self.skipped_steps = getattr(engine, "skipped_steps", 0)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if not self.captured:
            engine = self.trainer._engine()
            if (state.global_step != 1 or not self.trainer.gradient_cache.sealed
                    or self.trainer.accelerator.optimizer_step_was_skipped
                    or getattr(engine, "skipped_steps", 0) != self.skipped_steps):
                raise ValueError("Cannot label a skipped/incomplete optimizer update as step1")
            self.trainer._capture_parameter_snapshot("step1")
            self.captured = True
        return control


class GradientRecordingTrainer(Trainer):
    def __init__(self, *args, gradient_context=None, **kwargs):
        super().__init__(*args, **kwargs)
        for package, version in (("transformers", "4.57.3"), ("accelerate", "1.7.0")):
            if importlib.metadata.version(package) != version:
                raise ValueError("Gradient recording requires audited %s==%s" % (package, version))
        if self.args.fp16 or getattr(self.args, "past_index", -1) >= 0:
            raise ValueError("Gradient recording supports FP32/BF16 with past_index=-1")
        if self.is_fsdp_enabled or self.args.torch_compile:
            raise ValueError("Gradient recording supports native Trainer/DDP or ZeRO-3, without compile")
        self.gradient_context = gradient_context or {}
        self.gradient_path = record_directory(self.args)
        # All ranks independently see the same fresh directory. Only rank zero creates it.
        exists = [self.gradient_path.exists() if self.is_world_process_zero() else None]
        if dist.is_initialized():
            dist.broadcast_object_list(exists, src=0)
        if exists[0]:
            raise ValueError("Refusing to overwrite gradient record: " + str(self.gradient_path))
        parameter_record = bool(getattr(self.args, "lora_parameter_record", False))
        def initialize():
            for name in ("batch", "before", "after"):
                (self.gradient_path / name).mkdir(parents=True, exist_ok=False)
            if parameter_record:
                for name in ("step1", "final"):
                    (self.gradient_path / "parameters" / name).mkdir(parents=True, exist_ok=False)
            config = {"training": self.args.to_dict(), **self.gradient_context}
            (self.gradient_path / "resolved_config.yaml").write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
            repo = Path(__file__).resolve().parents[3]
            self.gradient_manifest = {"schema": SCHEMA, "status": "recording",
                "world_size": self.args.world_size, "configuration": config,
                "resolved_config_sha256": sha256(self.gradient_path / "resolved_config.yaml"),
                "provenance": provenance(repo), "stages": {},
                "initialization": "new A/B Kaiming uniform; inherited adapter unchanged",
                "gradient_semantics": "native Trainer loss, distributed reduction, unscaled, before clipping",
                "heatmap_root": self.args.gradient_heatmap_root}
            if parameter_record:
                self.gradient_manifest["parameter_snapshots"] = {
                    "schema": "lora-parameter-snapshots-v1", "status": "recording",
                    "semantics": "final - parameters after the first optimizer update",
                    "source_run_name": config["training"].get("run_name"), "stages": {}}
            self._publish()
        self._rank_io(lambda: initialize() if self.is_world_process_zero() else None)
        self.gradient_cache = EffectiveBatchCache()
        self.gradient_seen = set()
        self.gradient_replaying = False
        self.gradient_handles = []
        self.gradient_params = lora_parameters(self.model)
        if not self.gradient_params:
            raise ValueError("No trainable LoRA A/B matrices")
        if hasattr(self.train_dataset, "gradient_record") or hasattr(self.train_dataset, "list_data_dict"):
            self.train_dataset.gradient_record = True
        self.data_collator = IdentityCollator(self.data_collator)
        for name, parameter in self.gradient_params:
            def mark(gradient, key=name):
                self.gradient_seen.add(key)
                return gradient
            self.gradient_handles.append(parameter.register_hook(mark))
        if getattr(self.args, "lora_parameter_record", False):
            self.add_callback(_FirstParameterUpdateCallback(self))

    def train(self, *args, **kwargs):
        resume = args[0] if args else kwargs.get("resume_from_checkpoint")
        if getattr(self.args, "lora_parameter_record", False) and resume:
            raise ValueError("LoRA step1/final snapshots require a new tune; checkpoint resume is not supported")
        return super().train(*args, **kwargs)

    def _publish(self):
        write_json(self.gradient_path / "manifest.json", self.gradient_manifest)

    def _rank_io(self, action):
        """Propagate file errors to every rank before the next collective."""
        error = None
        try:
            action()
        except Exception as exception:
            error = "%s: %s" % (type(exception).__name__, exception)
        errors = [error]
        if dist.is_initialized():
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError("Gradient record rank failure: " + repr(errors))

    def _set_signature_columns_if_needed(self):
        super()._set_signature_columns_if_needed()
        if METADATA not in self._signature_columns:
            self._signature_columns.append(METADATA)

    def _engine(self):
        return self.deepspeed if self.is_deepspeed_enabled else None

    def _check_engine(self, engine):
        if engine is not None:
            if importlib.metadata.version("deepspeed") != "0.17.1":
                raise ValueError("Gradient replay requires audited deepspeed==0.17.1")
            if engine.zero_optimization_stage() != 3:
                raise ValueError("Gradient probe currently requires ZeRO stage 3 (or native Trainer)")
            if engine.optimizer.offload_optimizer or engine.optimizer.swap_optimizer:
                raise ValueError("Gradient replay currently requires non-offloaded ZeRO-3")

    def _capture_parameter_snapshot(self, stage):
        if stage not in ("step1", "final"):
            raise ValueError("Unsupported LoRA parameter snapshot stage: " + str(stage))
        def preflight():
            if stage in self.gradient_manifest["parameter_snapshots"]["stages"]:
                raise ValueError("Refusing to overwrite LoRA parameter snapshot: " + stage)
        self._rank_io(lambda: preflight() if self.is_world_process_zero() else None)
        tensors, entries, local_error = {}, [], None
        parameter_pairs = self.gradient_params
        for start in range(0, len(parameter_pairs), 8):
            chunk = parameter_pairs[start:start + 8]
            context = nullcontext()
            if self._engine() is not None:
                from deepspeed import zero
                context = zero.GatheredParameters([parameter for _, parameter in chunk], modifier_rank=0)
            # Gather in small groups to bound temporary GPU memory; only rank zero retains CPU copies.
            with context:
                if self.is_world_process_zero():
                    for name, parameter in chunk:
                        try:
                            shape = list(getattr(parameter, "ds_shape", parameter.shape))
                            value = parameter.detach()
                            if value.ndim != 2 or list(value.shape) != shape:
                                raise ValueError("Incomplete LoRA parameter snapshot: " + name)
                            value = value.float().cpu().clone().contiguous()
                            if not torch.isfinite(value).all():
                                raise ValueError("Nonfinite LoRA parameter snapshot: " + name)
                            tensors[name] = value
                            entries.append({"name": name, "shape": shape, "source_dtype": str(parameter.dtype),
                                            "dtype": "torch.float32",
                                            "status": "zero" if torch.count_nonzero(value) == 0 else "present"})
                        except Exception as error:
                            local_error = "%s: %s" % (type(error).__name__, error)
        def save():
            if local_error:
                raise ValueError(local_error)
            directory = self.gradient_path / "parameters" / stage
            saved, snapshot_config = _snapshot_peft_payload(self.model, tensors, entries)
            adapter_config = None
            if snapshot_config is not None:
                snapshot_config.save_pretrained(str(directory))
                adapter_config = {"file": str((directory / "adapter_config.json").relative_to(self.gradient_path)),
                                  "sha256": sha256(directory / "adapter_config.json")}
                path = directory / "adapter_model.safetensors"
            else:
                # CPU/toy nn.Modules do not carry PEFT adapter configuration.
                path = directory / "weights.safetensors"
            temporary = path.with_name(path.name + ".tmp")
            save_file(saved, str(temporary), metadata={"format": "pt"})
            os.replace(temporary, path)
            metadata = {"capture": "after_first_optimizer_update" if stage == "step1" else "training_end",
                        "global_step": self.state.global_step,
                        "file": str(path.relative_to(self.gradient_path)),
                        "sha256": sha256(path), "parameters": entries, "adapter_config": adapter_config}
            write_json(directory / "manifest.json", metadata)
            self.gradient_manifest["parameter_snapshots"]["stages"][stage] = metadata
            self._publish()
        self._rank_io(lambda: save() if self.is_world_process_zero() else None)

    def _capture(self, stage):
        engine = self._engine()
        tensors, parameters = {}, []
        for name, parameter in self.gradient_params:
            seen = torch.tensor(int(name in self.gradient_seen), device=self.args.device)
            if dist.is_initialized():
                dist.all_reduce(seen)
            count = int(seen.item())
            if count not in (0, self.args.world_size):
                raise ValueError("LoRA gradient absent on some ranks: " + name)
            if engine is not None and count:
                from deepspeed.utils import safe_get_full_grad
                gradient = safe_get_full_grad(parameter)
            else:
                gradient = parameter.grad if count else None
            shape = list(getattr(parameter, "ds_shape", parameter.shape))
            entry = {"name": name, "shape": shape, "observed_ranks": count, "status": "missing"}
            if gradient is not None:
                gradient = gradient.detach().float()
                if engine is not None:
                    gradient = gradient / float(engine.optimizer.loss_scale)
                if list(gradient.shape) != shape or not torch.isfinite(gradient).all():
                    raise ValueError("Nonfinite or incomplete gradient: " + name)
                if self.is_world_process_zero():
                    value = gradient.cpu().contiguous()
                    tensors[name] = value
                    entry.update(status="zero" if torch.count_nonzero(value) == 0 else "present",
                                 dtype=str(value.dtype), minimum=value.min().item(),
                                 maximum=value.max().item(), norm=value.norm().item())
            parameters.append(entry)
        def save():
            path = self.gradient_path / stage / "gradients.safetensors"
            save_file(tensors, str(path))
            metadata = {"global_step": self.state.global_step, "parameters": parameters,
                        "sha256": sha256(path), "file": str(path.relative_to(self.gradient_path)),
                        "loss_scale_removed": float(engine.optimizer.loss_scale) if engine else 1.0}
            write_json(self.gradient_path / stage / "manifest.json", metadata)
            self.gradient_manifest["stages"][stage] = metadata
            self._publish()
        self._rank_io(lambda: save() if self.is_world_process_zero() else None)

    def _seal_before(self):
        self.gradient_cache.seal()
        rank = self.args.process_index
        path = self.gradient_path / "batch" / ("rank-%05d.pt" % rank)
        self._rank_io(lambda: self.gradient_cache.save(path, rank, self.args.world_size))
        def record_batches():
            self.gradient_manifest["batch"] = [{"rank": i, "file": "batch/rank-%05d.pt" % i,
                "sha256": sha256(self.gradient_path / "batch" / ("rank-%05d.pt" % i))}
                for i in range(self.args.world_size)]
        self._rank_io(lambda: record_batches() if self.is_world_process_zero() else None)
        self._capture("before")

    def training_step(self, model, inputs, num_items_in_batch=None):
        inputs = dict(inputs)
        identities = inputs.pop(METADATA, None)
        if not self.gradient_cache.sealed:
            if identities is None:
                raise ValueError("Missing source identities in first effective batch")
            self.gradient_cache.capture(inputs, num_items_in_batch, identities,
                                        self.current_gradient_accumulation_steps)
        engine = self._engine()
        self._check_engine(engine)
        if engine is not None and not self.gradient_cache.sealed:
            original = engine.step
            def observe_step(*args, **kwargs):
                if engine.is_gradient_accumulation_boundary() and not self.gradient_cache.sealed:
                    self._seal_before()
                return original(*args, **kwargs)
            engine.step = observe_step
            try:
                return super().training_step(model, inputs, num_items_in_batch)
            finally:
                engine.step = original
        result = super().training_step(model, inputs, num_items_in_batch)
        if engine is None and self.accelerator.sync_gradients and not self.gradient_cache.sealed:
            self._seal_before()
        return result

    def _state_signature(self):
        engine = self._engine()
        parameters = {name: getattr(p, "ds_tensor", p) for name, p in self.model.named_parameters()}
        result = {"parameters": digest_state(parameters), "trainer_step": self.state.global_step,
                  "trainer_epoch": self.state.epoch,
                  "buffers": digest_state(dict(self.model.named_buffers())),
                  "parameter_grads": digest_state({n: p.grad for n, p in self.model.named_parameters()}),
                  "sync_gradients": self.accelerator.sync_gradients,
                  "accumulation_steps": self.current_gradient_accumulation_steps,
                  "optimizer": digest_state(self.optimizer.state_dict()),
                  "scheduler": digest_state(self.lr_scheduler.state_dict()) if self.lr_scheduler else None}
        if engine:
            result["deepspeed"] = {key: getattr(engine, key) for key in
                ("global_steps", "global_samples", "micro_steps", "gas_boundary_ctr")}
            result["zero_micro_step"] = engine.optimizer.micro_step_id
            result["zero_grad_buffer"] = digest_state(engine.optimizer.grad_partitions_flat_buffer)
            result["zero_averaged_gradients"] = digest_state(engine.optimizer.averaged_gradients)
        return result

    def finish_gradient_recording(self):
        if not self.gradient_cache.sealed:
            raise ValueError("Training ended before the first complete update")
        if getattr(self.args, "lora_parameter_record", False):
            def check_step1():
                if "step1" not in self.gradient_manifest["parameter_snapshots"]["stages"]:
                    raise ValueError("Training ended before the first LoRA parameter snapshot")
            self._rank_io(lambda: check_step1() if self.is_world_process_zero() else None)
        engine = self._engine()
        self._check_engine(engine)
        original_rng = rng_state()
        original_sync = self.accelerator.sync_gradients
        original_accumulation = self.current_gradient_accumulation_steps
        model_state = ModelReplayState(self.model)
        old_grads = [(p, cpu_copy(p.grad)) for _, p in self.gradient_params]
        before = self._state_signature()
        zero_state = ZeroReplayState(engine) if engine else None
        if zero_state:
            zero_state.begin()
        self.model.zero_grad(set_to_none=True)
        self.gradient_seen.clear()
        self.gradient_replaying = True
        try:
            batches = self.gradient_cache.microbatches
            for index, batch in enumerate(batches):
                boundary = index == len(batches) - 1
                self.accelerator.gradient_state._set_sync_gradients(boundary)
                if engine:
                    engine.set_gradient_accumulation_boundary(boundary)
                self.current_gradient_accumulation_steps = batch["accumulation_steps"]
                restore_rng(batch["rng"])
                context = nullcontext() if engine or boundary else self.accelerator.no_sync(self.model_wrapped)
                with context:
                    # Delegate loss normalization and backward to exactly the same Trainer implementation.
                    super().training_step(self.model_wrapped, cpu_copy(batch["inputs"]),
                                          self._prepare_input(cpu_copy(batch["num_items_in_batch"])))
            self._capture("after")
        finally:
            self.model.zero_grad(set_to_none=True)
            if zero_state:
                zero_state.restore()
            for parameter, gradient in old_grads:
                if gradient is not None:
                    parameter.grad = gradient.to(parameter.device)
            model_state.restore()
            self.accelerator.gradient_state._set_sync_gradients(original_sync)
            self.current_gradient_accumulation_steps = original_accumulation
            restore_rng(original_rng)
            self.gradient_replaying = False
        after = self._state_signature()
        if getattr(self.args, "lora_parameter_record", False):
            self._capture_parameter_snapshot("final")
        report = {"rank": self.args.process_index, "before": before, "after": after,
                  "unchanged": before == after, "rng_restored": digest_state(original_rng) == digest_state(rng_state())}
        def save_report():
            write_json(self.gradient_path / "after" / ("state-rank-%05d.json" % self.args.process_index), report)
            if not report["unchanged"] or not report["rng_restored"]:
                raise ValueError("End gradient probe changed training state")
        self._rank_io(save_report)
        def complete():
            self.gradient_manifest.update(status="complete", final_global_step=self.state.global_step,
                state_reports=[{"file": "after/state-rank-%05d.json" % i,
                                "sha256": sha256(self.gradient_path / "after" / ("state-rank-%05d.json" % i))}
                               for i in range(self.args.world_size)])
            if getattr(self.args, "lora_parameter_record", False):
                snapshots = self.gradient_manifest["parameter_snapshots"]
                if set(snapshots["stages"]) != {"step1", "final"}:
                    raise ValueError("Incomplete LoRA parameter snapshots")
                snapshots.update(status="complete", final_global_step=self.state.global_step)
            self._publish()
        self._rank_io(lambda: complete() if self.is_world_process_zero() else None)
        for handle in self.gradient_handles:
            handle.remove()
        return str(self.gradient_path)
