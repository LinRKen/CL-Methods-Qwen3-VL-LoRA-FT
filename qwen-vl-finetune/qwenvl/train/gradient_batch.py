"""Lossless first-update inputs and per-microbatch RNG. No media resampling."""
import copy
import random

import numpy as np
import torch

METADATA = "__gradient_samples__"


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def rng_state():
    n = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (n[0], torch.from_numpy(n[1].astype(np.int64)), n[2], n[3], n[4]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


class IdentityCollator:
    """Keep original loader/collator behavior, including fallback and packing."""
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, samples):
        identities = []
        inputs = []
        for sample in samples:
            if METADATA not in sample:
                raise ValueError("Missing actual source identity for gradient recording")
            identities.extend(sample[METADATA])
            inputs.append({key: value for key, value in sample.items() if key != METADATA})
        result = self.collator(inputs)
        result[METADATA] = identities
        return result


class EffectiveBatchCache:
    def __init__(self):
        self.microbatches = []
        self.sealed = False

    def capture(self, inputs, num_items, identities, accumulation_steps):
        if self.sealed:
            return
        self.microbatches.append({"inputs": cpu_copy(inputs), "num_items_in_batch": cpu_copy(num_items),
                                  "samples": cpu_copy(identities), "rng": rng_state(),
                                  "accumulation_steps": accumulation_steps})

    def seal(self):
        if not self.microbatches:
            raise ValueError("No effective batch was observed")
        expected = self.microbatches[0]["accumulation_steps"]
        if len(self.microbatches) != expected:
            raise ValueError("First update did not capture its complete accumulation window")
        self.sealed = True

    def save(self, path, rank, world_size):
        if not self.sealed:
            raise ValueError("Cannot publish an incomplete effective batch")
        torch.save({"rank": rank, "world_size": world_size, "microbatches": self.microbatches}, path)
