"""The Universal Brain encoder for one modality, as a Keras layer."""

import dataclasses
from collections.abc import Mapping
from typing import Any, NamedTuple

import tensorflow as tf

from lorascope.encoder.block import RMSNorm, TransformerBlock
from lorascope.encoder.input_layers import InputConfig, InputLayer, Tables


@dataclasses.dataclass(frozen=True)
class EncoderConfig:
    """The settings of an encoder for one modality."""

    model_name: str
    model_revision: str
    reference_commit: str
    dim: int
    depth: int
    heads: int
    mlp_dim: int
    n_register_tokens: int
    norm_eps: float
    group_norm_eps: float
    input: InputConfig
    #: TensorFlow's default on recent GPUs multiplies float32 matrices in TF32, which keeps
    #: only 10 mantissa bits. That moves the outputs by about 1e-2, so it is off here.
    allow_tf32: bool = False

    @property
    def layer_names(self) -> tuple[str, ...]:
        """The names of all activations that the encoder can return, in order."""
        names = ["input_projection", "embeddings"]
        for i in range(self.depth):
            names += [f"block_{i}/attention", f"block_{i}/mlp", f"block_{i}"]
        return (*names, "output")


class EncoderOutputs(NamedTuple):
    """Everything one forward pass computes."""

    #: ``(batch, tokens, dim)``, without the register tokens. Zero for invalid tokens.
    tokens: tf.Tensor
    #: One activation per name in ``EncoderConfig.layer_names``. Those named ``block_...``
    #: include the register tokens, which come last.
    layers: dict[str, tf.Tensor]
    #: ``(batch, heads, tokens, tokens)`` probabilities per block, registers included.
    attention: dict[str, tf.Tensor]


class EncoderModel(tf.keras.layers.Layer):
    """Input layer, register tokens, transformer blocks and a final normalization."""

    def __init__(self, config: EncoderConfig, tables: Tables, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.config = config
        self.input_layer = InputLayer(
            config.dim, config.input, config.group_norm_eps, tables, name="input"
        )
        self.blocks = [
            TransformerBlock(
                config.dim, config.heads, config.mlp_dim, config.norm_eps, name=f"block_{i}"
            )
            for i in range(config.depth)
        ]
        self.norm = RMSNorm(config.dim, config.norm_eps, name="norm")

    def build(self, input_shape: Any = None) -> None:
        layers: list[Any] = [self.input_layer, *self.blocks, self.norm]
        for layer in layers:
            layer.build(None)
        self.register_tokens = self.add_weight(
            name="register_tokens", shape=(self.config.n_register_tokens, self.config.dim)
        )
        self.built = True

    def call(self, inputs: Mapping[str, tf.Tensor]) -> EncoderOutputs:
        """Encode ``x`` with ``channel_positions``, or with ``sample_times`` for fMRI."""
        n_registers = self.config.n_register_tokens
        projected, tokens, valid = self.input_layer(inputs)

        # Invalid tokens start at zero and stay there: attention masks them, and neither
        # the normalizations nor the feed-forward networks have an offset.
        tokens = tf.where(valid[..., None], tokens, 0.0)
        layers = {"input_projection": projected, "embeddings": tokens}

        batch = tf.shape(tokens)[0]
        registers = tf.broadcast_to(self.register_tokens, (batch, n_registers, self.config.dim))
        x = tf.concat([tokens, registers], axis=1)
        valid = tf.concat([valid, tf.fill((batch, n_registers), True)], axis=1)

        attention = {}
        for i, block in enumerate(self.blocks):
            x, attended, transformed, probabilities = block(x, valid)
            layers[f"block_{i}/attention"] = attended
            layers[f"block_{i}/mlp"] = transformed
            layers[f"block_{i}"] = x
            attention[f"block_{i}"] = probabilities

        output = self.norm(x)[:, :-n_registers]
        layers["output"] = output
        return EncoderOutputs(output, layers, attention)
