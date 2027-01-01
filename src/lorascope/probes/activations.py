"""Collects activations for the probes, in portions that fit on a small GPU."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import tensorflow as tf

from lorascope.encoder import Encoder

#: Attention needs memory for every pair of tokens. At most this many pairs are computed at
#: once, except that one window is the minimum. A MEG window has 19 million.
MAX_TOKEN_PAIRS = 20_000_000

Activations = Mapping[str, tf.Tensor]


def default_layers(encoder: Encoder) -> tuple[str, ...]:
    """The attention and MLP output of every block, and the final output."""
    names = encoder.layer_names
    chosen = [name for name in names if name.endswith(("/attention", "/mlp"))]
    return (*chosen, "output")


def count_times(encoder: Encoder, inputs: Mapping[str, Any]) -> int:
    """How many tokens each channel has: one per time patch."""
    return -(-int(np.shape(inputs["x"])[2]) // encoder.config.input.patch_samples)


def split_windows(encoder: Encoder, inputs: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """The windows in portions that can go through the encoder together."""
    count, channels = np.shape(inputs["x"])[:2]
    spaces = channels / encoder.config.input.channels_per_patch
    tokens = spaces * count_times(encoder, inputs) + encoder.config.n_register_tokens
    size = max(1, int(MAX_TOKEN_PAIRS / tokens**2))
    for start in range(0, count, size):
        yield {name: values[start : start + size] for name, values in inputs.items()}


def layer_activations(
    encoder: Encoder, inputs: Mapping[str, Any], layer_names: Sequence[str]
) -> dict[str, tf.Tensor]:
    """The same as ``encoder.get_layer_activations``, but in portions."""
    parts = [
        encoder.get_layer_activations(part, layer_names) for part in split_windows(encoder, inputs)
    ]
    return {name: tf.concat([part[name] for part in parts], axis=0) for name in layer_names}


def valid_tokens(activations: tf.Tensor) -> tf.Tensor:
    """Which tokens stand for a real signal, as ``(windows, tokens)`` booleans.

    The tokens of padded channels are zero in every layer after the input.
    """
    return tf.reduce_any(activations != 0, axis=-1)


def select_tokens(
    activations: Activations, valid: tf.Tensor, max_tokens: int | None = None
) -> dict[str, tf.Tensor]:
    """Valid tokens as examples: ``(windows, tokens, dim)`` becomes ``(examples, dim)``.

    Every layer gives the same tokens, in the same order. If there are more than
    ``max_tokens``, evenly spaced ones are taken.
    """
    indices = tf.where(valid)
    count = int(indices.shape[0])
    if max_tokens is not None and count > max_tokens:
        indices = tf.gather(indices, evenly_spaced(count, max_tokens))
    return {name: tf.gather_nd(values, indices) for name, values in activations.items()}


def evenly_spaced(count: int, wanted: int) -> Any:
    """At most ``wanted`` different positions among ``count``, from the first to the last."""
    return np.linspace(0, count - 1, min(count, wanted)).round().astype(np.int64)


def pool_tokens(
    activations: tf.Tensor,
    pooling: Literal["mean", "last"] = "mean",
    times: int | None = None,
    valid: tf.Tensor | None = None,
) -> tf.Tensor:
    """One vector per window: ``(windows, tokens, dim)`` becomes ``(windows, dim)``.

    ``mean`` averages all valid tokens. ``last`` averages those of the last time patch over
    the channels. It needs ``times``, the number of time patches. Without ``valid``, the
    tokens that are not zero count.
    """
    if valid is None:
        valid = valid_tokens(activations)
    if pooling == "last":
        if times is None:
            raise ValueError("pooling 'last' needs the number of time patches")
        # Tokens are ordered by channel, and by time within a channel.
        activations, valid = activations[:, times - 1 :: times], valid[:, times - 1 :: times]
    weights = tf.cast(valid, activations.dtype)[..., None]
    return tf.math.divide_no_nan(
        tf.reduce_sum(activations * weights, axis=1), tf.reduce_sum(weights, axis=1)
    )
