"""LoRA adapters for the encoder, written from scratch. See docs/lora.md."""

from lorascope.lora.adapter import AdapterRegistry, LoRAAdapter, apply_adapter
from lorascope.lora.config import LoRAConfig, load_lora_config
from lorascope.lora.inject import (
    count_trainable_params,
    inject_lora,
    list_targets,
    lora_layers,
    share_frozen_weights,
)
from lorascope.lora.layer import LoRALinear, wrap

__all__ = [
    "AdapterRegistry",
    "LoRAAdapter",
    "LoRAConfig",
    "LoRALinear",
    "apply_adapter",
    "count_trainable_params",
    "inject_lora",
    "list_targets",
    "load_lora_config",
    "lora_layers",
    "share_frozen_weights",
    "wrap",
]
