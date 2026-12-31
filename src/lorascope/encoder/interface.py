"""The encoder as the rest of LoRAscope uses it."""

import dataclasses
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np
import tensorflow as tf

from lorascope.encoder.input_layers import (
    INVALID,
    N_FEATURES,
    N_POSITION,
    N_REGION,
    N_REGION_ROWS,
    N_TYPE_ROWS,
    channel_features,
)
from lorascope.encoder.model import EncoderConfig, EncoderModel
from lorascope.encoder.weights import (
    WeightsPath,
    config_from_dict,
    load_config,
    load_tables,
    load_weights,
)

#: Either a mapping of named inputs or, for fMRI only, the signal alone.
Inputs = Mapping[str, Any] | Any

# SavedModel sets this folder aside for files that TensorFlow itself does not read.
_CONFIG_FILE = Path("assets.extra", "lorascope.json")


class _Graphs(tf.Module):
    """The compiled functions of an encoder, which are also what a SavedModel stores."""

    def __init__(self, model: EncoderModel) -> None:
        super().__init__()
        self.model = model
        signals = {"x": tf.TensorSpec((None, None, None), tf.float32, "x")}
        if columns := model.config.input.position_columns:
            spec = tf.TensorSpec((None, None, columns), tf.float32, "channel_positions")
            signals["channel_positions"] = spec
        else:
            signals["sample_times"] = tf.TensorSpec((None, None, 2), tf.float32, "sample_times")
        # Each function returns one kind of output, so that TensorFlow skips the others.
        self.encode = tf.function(lambda x: model(x).tokens, input_signature=[signals])
        self.layers = tf.function(lambda x: model(x).layers, input_signature=[signals])
        self.attention = tf.function(lambda x: model(x).attention, input_signature=[signals])


class Encoder:
    """A frozen-architecture brain encoder for one modality.

    Inputs are a mapping with these names, all float32:

    - ``x``: ``(batch, channels, samples)`` signal at the modality's sampling rate. Its end is
      padded with zeros to a whole number of patches.
    - ``channel_positions``: ``(batch, channels, columns)``, for every modality but fMRI.
      The columns are xyz; for MEG, xyz, direction and one-hot coil class (magnetometer,
      gradiometer); for iEEG and fNIRS, xyz, optionally followed by two region codes and the
      channel type. xyz is in metres, but for iEEG it is in metres times 4.348.
      A channel whose columns are all -0.1 is padding, and an xyz of zeros is unknown.
    - ``channel_regions`` and ``channel_types``: optional, for iEEG and fNIRS, if
      ``channel_positions`` holds xyz only. -1 stands for unknown.
    - ``sample_times``: optional, for fMRI: ``(batch, samples, 2)`` seconds and a flag that is
      0 for padding.

    Outputs have one token per spatial patch and time patch, ordered by spatial patch and
    then by time. Tokens of padded channels and empty windows are zero.

    Creating an encoder turns TensorFlow's TF32 mode off for the whole process, because it
    costs about two decimal digits. Pass ``config_overrides={"allow_tf32": True}`` to leave
    the mode as it is.
    """

    def __init__(
        self,
        weights_path: WeightsPath,
        modality: str,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        """Build the encoder for ``modality`` and load its weights."""
        self.config: EncoderConfig = load_config(weights_path, modality, config_overrides)
        _set_precision(self.config)
        self._tables = load_tables(weights_path, modality)
        self.model: EncoderModel | None = EncoderModel(self.config, self._tables, name="encoder")
        self.model.build()
        load_weights(self.model, weights_path)
        self._graphs: Any = _Graphs(self.model)

    def __call__(self, inputs: Inputs) -> tf.Tensor:
        """The same as ``encode``."""
        return self.encode(inputs)

    def encode(self, inputs: Inputs) -> tf.Tensor:
        """The ``(batch, tokens, dim)`` output, without the register tokens."""
        return self._graphs.encode(self._prepare(inputs))

    def get_layer_activations(
        self, inputs: Inputs, layer_names: Sequence[str], *, include_registers: bool = False
    ) -> dict[str, tf.Tensor]:
        """The ``(batch, tokens, dim)`` activations of the layers in ``layer_names``.

        ``config.layer_names`` lists the valid names. With ``include_registers``, the
        activations of blocks also hold the register tokens, at the end.
        """
        if isinstance(layer_names, str):
            raise TypeError("layer_names must be a sequence of names, not one string")
        if unknown := [name for name in layer_names if name not in self.config.layer_names]:
            raise ValueError(f"unknown layers {unknown}, expected some of {self.layer_names}")
        layers = self._graphs.layers(self._prepare(inputs))
        end = None if include_registers else -self.config.n_register_tokens
        return {
            name: layers[name][:, :end] if name.startswith("block_") else layers[name]
            for name in layer_names
        }

    def get_attention_maps(self, inputs: Inputs) -> dict[str, tf.Tensor]:
        """The ``(batch, heads, tokens, tokens)`` attention probabilities of each block.

        They include the register tokens, at the end of both token axes: without them, the
        rows would not sum to 1. The rows of invalid tokens are zero.
        """
        maps: dict[str, tf.Tensor] = self._graphs.attention(self._prepare(inputs))
        return maps

    def lora_targets(self) -> list[tuple[str, Any]]:
        """The path and Keras layer of every linear layer that LoRA can adapt.

        These are ``input/patch_projection``, the layer that turns patches into tokens, and
        ``wq``, ``wk``, ``wv`` and ``wo`` in the attention of each block. Once
        ``lorascope.lora.inject_lora`` has wrapped some of them, only those are listed.
        """
        model = self._require_model()
        projection = model.input_layer.projection
        is_fmri = self.config.input.modality == "fmri"
        targets = [("input/patch_projection", projection.up if is_fmri else projection.linear)]
        targets += [
            (f"block_{i}/attention/{name}", getattr(block.attention, name))
            for i, block in enumerate(model.blocks)
            for name in ("wq", "wk", "wv", "wo")
        ]
        return [target for target in targets if hasattr(target[1], "base_layer")] or targets

    def copy(self) -> Self:
        """An independent encoder with the same weights."""
        original = self._require_model()
        model = EncoderModel(self.config, self._tables, name="encoder")
        model.build()
        if len(model.weights) != len(original.weights):
            raise RuntimeError("an encoder with LoRA layers cannot be copied")
        for variable, value in zip(model.weights, original.weights, strict=True):
            variable.assign(value)
        encoder = type(self).__new__(type(self))
        encoder.config = self.config
        encoder.model = model
        encoder._tables = self._tables
        encoder._graphs = _Graphs(model)
        return encoder

    def _require_model(self) -> EncoderModel:
        if self.model is None:
            raise RuntimeError(
                "an encoder loaded from a SavedModel has no Keras layers to adapt: "
                "create it from the weights file instead"
            )
        return self.model

    @property
    def layer_names(self) -> tuple[str, ...]:
        """The names that ``get_layer_activations`` accepts."""
        return self.config.layer_names

    def summary(self) -> str:
        """A description of the architecture and, unless loaded from a SavedModel, of the
        number of parameters in each part."""
        config, inputs = self.config, self.config.input
        lines = [
            f"{config.model_name} ({inputs.modality}), revision {config.model_revision[:12]}",
            f"  {config.depth} blocks, width {config.dim}, {config.heads} heads, "
            f"MLP width {config.mlp_dim}, {config.n_register_tokens} register tokens",
            f"  {inputs.sample_rate:g} Hz input, {inputs.patch_samples} samples per token",
        ]
        if self.model is not None:
            parts: list[Any] = [self.model.input_layer, *self.model.blocks, self.model.norm]
            lines += [f"  {part.name:<10} {part.count_params():>12,} parameters" for part in parts]
            lines.append(f"  {'total':<10} {self.model.count_params():>12,} parameters")
        return "\n".join(lines)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write a SavedModel to the directory ``path``. It contains the weights, so keep
        it out of Git."""
        tf.saved_model.save(self._graphs, os.fspath(path))
        config_file = Path(path) / _CONFIG_FILE
        config_file.parent.mkdir(exist_ok=True)
        config_file.write_text(json.dumps(dataclasses.asdict(self.config), indent=2) + "\n")

    @classmethod
    def from_savedmodel(cls, path: str | os.PathLike[str], modality: str) -> Self:
        """Load what ``save`` wrote. Everything but ``lora_targets`` and ``copy``
        works as before."""
        config = config_from_dict(json.loads((Path(path) / _CONFIG_FILE).read_text()))
        if config.input.modality != modality:
            raise ValueError(f"{path} holds an encoder for {config.input.modality!r}")
        _set_precision(config)
        encoder = cls.__new__(cls)
        encoder.config = config
        encoder.model = None
        encoder._graphs = tf.saved_model.load(os.fspath(path))
        return encoder

    def _prepare(self, inputs: Inputs) -> dict[str, tf.Tensor]:
        """Check the inputs and bring them into the form that the graphs take."""
        settings = self.config.input
        is_fmri = settings.modality == "fmri"
        if not isinstance(inputs, Mapping):
            inputs = {"x": inputs}
        allowed = {"x", "sample_times"} if is_fmri else {"x", "channel_positions"}
        if settings.position_columns == N_FEATURES:
            allowed |= {"channel_regions", "channel_types"}
        required = {"x"} if is_fmri else {"x", "channel_positions"}
        if not required <= inputs.keys() <= allowed:
            raise ValueError(
                f"{settings.modality} inputs need {sorted(required)} and may have "
                f"{sorted(allowed)}, got {sorted(inputs)}"
            )
        tensors = {k: tf.cast(tf.convert_to_tensor(v), tf.float32) for k, v in inputs.items()}
        x = tensors["x"]
        if x.shape.rank != 3:
            raise ValueError(f"x must be (batch, channels, samples), got {x.shape}")

        if is_fmri:
            times = tensors.get("sample_times")
            if times is None:
                seconds = tf.range(tf.shape(x)[2], dtype=tf.float32) / settings.sample_rate
                times = tf.stack([seconds, tf.ones_like(seconds)], axis=-1)
                times = tf.broadcast_to(times, (tf.shape(x)[0], tf.shape(x)[2], 2))
            elif not times.shape.is_compatible_with((x.shape[0], x.shape[2], 2)):
                raise ValueError(f"sample_times {times.shape} do not fit x {x.shape}")
            return {"x": x, "sample_times": times}

        positions = tensors["channel_positions"]
        if settings.position_columns == N_FEATURES and positions.shape[-1] in (3, N_FEATURES):
            positions = channel_features(
                positions, tensors.get("channel_regions"), tensors.get("channel_types")
            )
        if not positions.shape.is_compatible_with((*x.shape[:2], settings.position_columns)):
            raise ValueError(
                f"channel_positions {positions.shape} do not fit x {x.shape}: "
                f"{settings.modality} has {settings.position_columns} columns per channel"
            )
        if tf.executing_eagerly():
            _check_channels(positions.numpy(), settings.position_columns, settings.modality)
        return {"x": x, "channel_positions": positions}


def _set_precision(config: EncoderConfig) -> None:
    if not config.allow_tf32:
        tf.config.experimental.enable_tensor_float_32_execution(False)


def _check_channels(positions: Any, columns: int, modality: str) -> None:
    """Reject channel descriptions that the encoder would silently misread."""
    invalid = np.float32(INVALID)
    if columns == N_FEATURES:
        regions = positions[..., N_POSITION : N_POSITION + N_REGION]
        types = positions[..., N_POSITION + N_REGION :]
        for name, codes, rows in (
            ("region", regions, N_REGION_ROWS),
            ("type", types, N_TYPE_ROWS),
        ):
            # The last row of each table stands for "unknown" and has no code of its own.
            codes = codes[codes != invalid]
            if np.any((codes < 0) | (codes >= rows - 1) | (codes % 1 != 0)):
                raise ValueError(f"channel {name} codes must be whole numbers from 0 to {rows - 2}")
    if modality == "fnirs":
        if positions.shape[1] % 2:
            raise ValueError("fNIRS channels must come in (HbO, HbR) pairs")
        first, second = positions[:, 0::2], positions[:, 1::2]
        padding = (first == invalid).all(-1) | (second == invalid).all(-1)
        if np.any((np.abs(first - second).max(-1) > 1e-6) & ~padding):
            raise ValueError("the two channels of each fNIRS pair must have the same position")
