"""The transformer block: pre-norm attention and a SwiGLU feed-forward network."""

from typing import Any

import tensorflow as tf

from lorascope.encoder.attention import Attention


class RMSNorm(tf.keras.layers.Layer):
    """Root-mean-square normalization over the last axis, with a scale and no offset."""

    def __init__(self, dim: int, epsilon: float, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim
        self.epsilon = epsilon

    def build(self, input_shape: Any) -> None:
        self.scale = self.add_weight(name="scale", shape=(self.dim,), initializer="ones")
        self.built = True

    def call(self, x: tf.Tensor) -> tf.Tensor:
        mean_square = tf.reduce_mean(tf.square(x), axis=-1, keepdims=True)
        return x * tf.math.rsqrt(mean_square + self.epsilon) * self.scale


class FeedForward(tf.keras.layers.Layer):
    """SwiGLU: ``w2(silu(w1(x)) * w3(x))``, without biases."""

    def __init__(self, dim: int, hidden_dim: int, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w1 = tf.keras.layers.Dense(hidden_dim, use_bias=False, name="w1", dtype="float32")
        self.w2 = tf.keras.layers.Dense(dim, use_bias=False, name="w2", dtype="float32")
        self.w3 = tf.keras.layers.Dense(hidden_dim, use_bias=False, name="w3", dtype="float32")

    def build(self, input_shape: Any) -> None:
        self.w1.build((None, None, self.dim))
        self.w2.build((None, None, self.hidden_dim))
        self.w3.build((None, None, self.dim))
        self.built = True

    def call(self, x: tf.Tensor) -> tf.Tensor:
        gate = self.w1(x)
        return self.w2(gate * tf.sigmoid(gate) * self.w3(x))


class TransformerBlock(tf.keras.layers.Layer):
    """``h = x + attention(norm(x))``, then ``h + mlp(norm(h))``."""

    def __init__(
        self, dim: int, heads: int, mlp_dim: int, norm_epsilon: float, **kwargs: Any
    ) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim
        self.attention_norm = RMSNorm(dim, norm_epsilon, name="attention_norm")
        self.attention = Attention(dim, heads, name="attention")
        self.mlp_norm = RMSNorm(dim, norm_epsilon, name="mlp_norm")
        self.mlp = FeedForward(dim, mlp_dim, name="mlp")

    def build(self, input_shape: Any) -> None:
        for layer in (self.attention_norm, self.attention, self.mlp_norm, self.mlp):
            layer.build((None, None, self.dim))
        self.built = True

    def call(
        self, x: tf.Tensor, valid: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        """Returns the block's output, its attention output, its MLP output, and its
        attention probabilities."""
        attended, probabilities = self.attention(self.attention_norm(x), valid)
        h = x + attended
        transformed = self.mlp(self.mlp_norm(h))
        return h + transformed, attended, transformed, probabilities
