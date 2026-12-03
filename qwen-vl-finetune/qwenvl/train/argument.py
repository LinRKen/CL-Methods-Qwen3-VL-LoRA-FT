import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    processor_name_or_path: Optional[str] = field(default=None)
    adapter_name_or_path: Optional[str] = field(default=None)
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)

@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    annotation_path: Optional[str] = field(default=None)
    media_root: Optional[str] = field(default=None)
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = 2


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    resume_checkpoint_path: Optional[str] = field(default=None)
    final_adapter_dir: Optional[str] = field(default=None)
    save_strategy: str = field(default="no")
    save_only_model: bool = field(default=True)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None

    ## Lora config
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)
    # Exploration: both new matrices are random, so the initial BA is nonzero.
    lora_random_ab: bool = field(default=True)
    lora_init_seed: int = field(default=42)
    gradient_record: bool = field(default=False)
    lora_parameter_record: bool = field(default=False)
    gradient_record_root: str = field(default="/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/gradient-records")
    gradient_heatmap_root: str = field(default="/home/linruikang/data/results/CL-Methods/Qwen3-VL/LoRA-FT/visualization/heatmaps")
    gradient_record_dir: Optional[str] = field(default=None)
