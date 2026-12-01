"""Seed-isolated, full-shape initialization, including ZeRO-3 parameters."""
from contextlib import contextmanager, nullcontext
import math
import random
import numpy as np
import torch


def lora_parameters(model):
    return [(name, parameter) for name, parameter in model.named_parameters()
            if parameter.requires_grad and (".lora_A." in name or ".lora_B." in name)]


@contextmanager
def isolated_initialization(seed):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.cuda.current_device()] if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        random.seed(seed)
        np.random.seed(seed % (2 ** 32))
        # torch.manual_seed also seeds every visible CUDA device. Only touch the
        # current rank's device, whose state is protected by fork_rng.
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def randomize_lora_ab(model, seed):
    """Both matrices use Linear's Kaiming uniform U(-1/sqrt(fan_in), +...).

    A private CPU generator creates full tensors. All ranks enter each ZeRO
    gather; modifier_rank broadcasts the initialized parameter partitions.
    Existing adapters must never be passed here.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for name, parameter in lora_parameters(model):
        if hasattr(parameter, "ds_id"):
            from deepspeed import zero
            context = zero.GatheredParameters([parameter], modifier_rank=0)
        else:
            context = nullcontext()
        with context, torch.no_grad():
            if parameter.ndim != 2:
                raise ValueError("Expected a matrix for " + name)
            bound = 1 / math.sqrt(parameter.shape[1])
            value = torch.empty(tuple(parameter.shape), dtype=torch.float32).uniform_(
                -bound, bound, generator=generator)
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
