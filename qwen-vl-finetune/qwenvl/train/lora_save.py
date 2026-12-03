"""Final LoRA export without full-model gathering or recovery checkpoints."""

from contextlib import nullcontext
from pathlib import Path


FINAL_ADAPTER_ONLY = "final_adapter_only"


def final_lora_adapter_dir(args):
    """Keep a standalone entry's monitoring logs outside its PEFT directory."""
    return Path(args.final_adapter_dir) if args.final_adapter_dir else Path(args.output_dir) / "adapter"


def require_compact_lora_saving(args):
    """Reject incompatible writes before model loading or training starts."""
    strategy = getattr(args.save_strategy, "value", args.save_strategy)
    if strategy != "no" or not args.save_only_model or not args.save_safetensors:
        raise ValueError("LoRA requires save_strategy=no, save_only_model=true and save_safetensors=true; "
                         "only the final adapter is saved")
    if args.resume_checkpoint_path is not None:
        raise ValueError("Compact LoRA runs do not restore optimizer state; restart the task from its parent adapter/base")
    if args.push_to_hub or args.load_best_model_at_end:
        raise ValueError("Compact LoRA saving does not support automatic Hub saves or best-checkpoint loading")


def save_final_lora_adapter(trainer, output_dir):
    """All ranks gather A/B tensors only; global rank zero writes PEFT files.

    Deliberately bypass Trainer.save_model: its ZeRO-3 fallback can write a
    full DeepSpeed checkpoint, even when Trainer.save_only_model is true.
    """
    import torch
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict

    model = trainer.accelerator.unwrap_model(trainer.model)
    if not isinstance(model, PeftModel) or set(model.peft_config) != {"default"}:
        raise ValueError("Final LoRA export requires exactly one default PEFT adapter")
    config = model.peft_config["default"]
    if (getattr(config, "bias", "none") != "none" or getattr(config, "modules_to_save", None)
            or getattr(config, "use_dora", False)):
        raise ValueError("Only plain LoRA A/B matrices may be exported")
    parameters = []
    for name, parameter in model.named_parameters():
        is_lora = name.endswith((".lora_A.default.weight", ".lora_B.default.weight"))
        if parameter.requires_grad and not is_lora:
            raise ValueError("Unexpected trainable non-LoRA parameter: " + name)
        if is_lora:
            if not parameter.requires_grad or "visual" in name.split("."):
                raise ValueError("Expected trainable language LoRA parameter: " + name)
            parameters.append((name, parameter))
    if not parameters:
        raise ValueError("No LoRA matrices to export")
    state_dict = {}
    main = trainer.is_world_process_zero()
    trainer.accelerator.wait_for_everyone()
    for name, parameter in sorted(parameters):
        context = nullcontext()
        if hasattr(parameter, "ds_id"):
            from deepspeed import zero
            context = zero.GatheredParameters([parameter], modifier_rank=None)
        with context:
            if main:
                state_dict[name] = parameter.detach().to(device="cpu").clone().contiguous()
    stats = None
    if main:
        payload = get_peft_model_state_dict(model, state_dict=state_dict, adapter_name="default",
                                            save_embedding_layers=False)
        if len(payload) != len(parameters) or any(
                not key.endswith((".lora_A.weight", ".lora_B.weight")) or value.ndim != 2
                or not torch.isfinite(value).all().item() for key, value in payload.items()):
            raise ValueError("Incomplete, non-finite or non-LoRA final adapter payload")
        output = Path(output_dir)
        if output.exists() and any(output.iterdir()):
            raise ValueError("Final adapter directory must be empty or absent")
        model.save_pretrained(str(output), state_dict=state_dict, selected_adapters=["default"],
                              safe_serialization=True, save_embedding_layers=False)
        if trainer.processing_class is not None:
            trainer.processing_class.save_pretrained(str(output))
        stats = {"tensor_count": len(payload), "numel": sum(value.numel() for value in payload.values()),
                 "dtypes": sorted({str(value.dtype) for value in payload.values()})}
    trainer.accelerator.wait_for_everyone()
    return stats
