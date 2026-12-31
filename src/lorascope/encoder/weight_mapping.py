"""Which TensorFlow variable each PyTorch checkpoint tensor goes to, and how."""

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from lorascope.encoder.model import EncoderConfig

Array = npt.NDArray[Any]

#: Changes of memory layout between the two frameworks.
TRANSFORMS: dict[str, Callable[[Array], Array]] = {
    "copy": lambda value: value,
    # Linear: (out, in) to Dense: (in, out)
    "linear": lambda value: value.T,
    # Conv1d: (out, in, width) to conv1d: (width, in, out)
    "conv1d": lambda value: np.transpose(value, (2, 1, 0)),
}


@dataclasses.dataclass(frozen=True)
class Target:
    """The path of a variable inside ``EncoderModel``, and the transform that fits it."""

    path: str
    transform: str = "copy"


def weight_mapping(config: EncoderConfig) -> dict[str, Target]:
    """PyTorch name to TensorFlow variable, for every tensor that ``config`` needs."""
    mapping = {
        "register_tokens": Target("register_tokens"),
        "encoder.norm.weight": Target("norm/scale"),
    }
    for i in range(config.depth):
        source, block = f"encoder.layers.{i}", f"block_{i}"
        mapping[f"{source}.attention_norm.weight"] = Target(f"{block}/attention_norm/scale")
        mapping[f"{source}.ffn_norm.weight"] = Target(f"{block}/mlp_norm/scale")
        for name in ("wq", "wk", "wv", "wo"):
            path = f"{block}/attention/{name}/kernel"
            mapping[f"{source}.attention.{name}.weight"] = Target(path, "linear")
        for name in ("w1", "w2", "w3"):
            path = f"{block}/mlp/{name}/kernel"
            mapping[f"{source}.feed_forward.{name}.weight"] = Target(path, "linear")

    prefix = f"tokenizers.{config.input.modality}"
    mapping[f"{prefix}.encoder_modality_embed"] = Target("input/modality_embedding")
    mapping[f"{prefix}.encoder_pos_embeds.time.omega"] = Target("input/time/omega")
    parts = _projection(config) | _positions(config)
    return mapping | {f"{prefix}.{name}": target for name, target in parts.items()}


def _projection(config: EncoderConfig) -> dict[str, Target]:
    """The tensors that turn patches into tokens."""
    source, path = "input_proj.module", "input/projection"
    if config.input.projection == "Mlp":
        return {
            f"{source}.weight": Target(f"{path}/linear/kernel", "linear"),
            f"{source}.bias": Target(f"{path}/linear/bias"),
        }
    if config.input.projection == "PatchLayers":
        return {
            f"{source}.weight": Target(f"{path}/kernel"),
            f"{source}.bias": Target(f"{path}/bias"),
            f"{source}.up.weight": Target(f"{path}/up/kernel", "linear"),
        }
    assert config.input.conv is not None
    mapping = {
        f"{source}.proj.weight": Target(f"{path}/linear/kernel", "linear"),
        f"{source}.proj.bias": Target(f"{path}/linear/bias"),
    }
    for i in range(len(config.input.conv.kernel_sizes)):
        # The reference's list repeats: convolution, group normalization, GELU.
        conv, norm = f"{source}.layers.{3 * i}", f"{source}.layers.{3 * i + 1}"
        mapping[f"{conv}.weight"] = Target(f"{path}/conv_{i}/kernel", "conv1d")
        mapping[f"{conv}.bias"] = Target(f"{path}/conv_{i}/bias")
        mapping[f"{norm}.weight"] = Target(f"{path}/conv_{i}/norm_scale")
        mapping[f"{norm}.bias"] = Target(f"{path}/conv_{i}/norm_offset")
    return mapping


def _positions(config: EncoderConfig) -> dict[str, Target]:
    """The tensors that embed channel positions and features."""
    source, path = "encoder_pos_embeds.space", "input/position"
    encoding = config.input.position_encoding
    mapping = {}
    if encoding == "MegSensorEmbeddings":
        mapping[f"{source}.sensor_proj.weight"] = Target(f"{path}/sensor/kernel", "linear")
    elif encoding == "ChannelFeatureEmbeddings":
        mapping[f"{source}.region_embed.weight"] = Target(f"{path}/region_table")
        mapping[f"{source}.type_embed.weight"] = Target(f"{path}/type_table")
    fourier = source if encoding == "ChannelPositionEmbeddings" else f"{source}.positions"
    mapping[f"{fourier}.frequencies"] = Target(f"{path}/frequencies")
    mapping[f"{fourier}.unknown"] = Target(f"{path}/unknown")
    return mapping
