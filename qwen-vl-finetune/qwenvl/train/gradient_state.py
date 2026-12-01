"""Restore forward caches and ZeRO-3 accumulation state after a gradient probe."""
import copy
import hashlib

import torch

from .gradient_batch import cpu_copy


def digest_state(value):
    """Hash tensor values/dtypes/shapes, without pickle's object/storage identities."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(repr(key).encode()); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())
    visit(value)
    return digest.hexdigest()


class ModelReplayState:
    """Buffers include rotary caches; Qwen also keeps non-buffer rope_deltas."""
    CACHE_NAMES = ("rope_deltas", "max_seq_len_cached", "attention_scaling")

    def __init__(self, model):
        self.modules = []
        for module in model.modules():
            buffers = {key: (value, cpu_copy(value)) for key, value in module._buffers.items()}
            caches = {key: (key in vars(module), vars(module).get(key), cpu_copy(vars(module).get(key)))
                      for key in self.CACHE_NAMES}
            self.modules.append((module, module.training, buffers, caches))

    def restore(self):
        with torch.no_grad():
            for module, mode, buffers, caches in self.modules:
                module.training = mode
                for key in set(module._buffers) - set(buffers):
                    del module._buffers[key]
                for key, (original, value) in buffers.items():
                    module._buffers[key] = original
                    if original is not None:
                        original.data = value.to(original.device)
                for key, (existed, original, value) in caches.items():
                    if existed:
                        if isinstance(original, torch.Tensor):
                            original.data = value.to(original.device)
                            setattr(module, key, original)
                        else:
                            setattr(module, key, value)
                    elif key in vars(module):
                        delattr(module, key)


class ZeroReplayState:
    """Only DeepSpeed 0.17.1, non-offloaded ZeRO-3 is supported.

    No engine step runs during replay. Adam state/master weights are therefore
    read/hashed, never copied or restored. Backward's accumulation buffers, view
    maps and micro-step fields are restored explicitly. Scratch timing/trace
    statistics are not training/checkpoint state.
    """
    OPT_FIELDS = ("micro_step_id", "is_gradient_accumulation_boundary",
                  "params_already_reduced", "is_partition_reduced")
    ENGINE_FIELDS = ("_is_gradient_accumulation_boundary", "losses", "summary_events")
    BUFFER_FIELDS = ("grad_partitions_flat_buffer", "inf_or_nan_tracker",
                     "_DeepSpeedZeroOptimizer_Stage3__ipg_bucket_flat_buffer")

    def __init__(self, engine):
        self.engine, self.optimizer = engine, engine.optimizer
        self.step = engine.step
        self.engine_fields = {key: copy.deepcopy(getattr(engine, key)) for key in self.ENGINE_FIELDS
                              if hasattr(engine, key)}
        self.optimizer_fields = {key: copy.deepcopy(getattr(self.optimizer, key)) for key in self.OPT_FIELDS}
        # Keep old tensor views into grad_partitions_flat_buffer, with independent
        # dictionaries/lists so the epilogue cannot change the saved mapping.
        self.averaged = {key: list(value) if isinstance(value, list) else value
                         for key, value in self.optimizer.averaged_gradients.items()}
        self.buffers = [(getattr(self.optimizer, key), cpu_copy(getattr(self.optimizer, key)))
                        for key in self.BUFFER_FIELDS
                        if isinstance(getattr(self.optimizer, key, None), torch.Tensor)]
        self.monitor_enabled = engine.monitor.enabled

    def begin(self):
        self.engine.step = lambda *args, **kwargs: None
        self.engine.monitor.enabled = False
        self.optimizer.zero_grad()

    def restore(self):
        self.engine.step = self.step
        self.optimizer.zero_grad()
        with torch.no_grad():
            for original, value in self.buffers:
                original.copy_(value.to(original.device))
        self.optimizer.averaged_gradients = self.averaged
        for key, value in self.optimizer_fields.items():
            setattr(self.optimizer, key, value)
        for key, value in self.engine_fields.items():
            setattr(self.engine, key, value)
        self.engine.monitor.enabled = self.monitor_enabled
