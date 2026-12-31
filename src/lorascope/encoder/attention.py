"""Multi-head self-attention that matches the PyTorch reference."""

import math
from typing import Any

import tensorflow as tf


class Attention(tf.keras.layers.Layer):
    """Bidirectional scaled dot-product attention without biases, dropout or rotary embeddings.

    The reference removes invalid tokens before attention. This layer keeps them and masks
    them instead, which gives the same result for the valid tokens. Invalid tokens are never
    attended to, and their own outputs and attention rows are zero.
    """

    def __init__(self, dim: int, heads: int, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        # Named as in the reference, so that LoRA configurations carry over.
        self.wq = tf.keras.layers.Dense(dim, use_bias=False, name="wq", dtype="float32")
        self.wk = tf.keras.layers.Dense(dim, use_bias=False, name="wk", dtype="float32")
        self.wv = tf.keras.layers.Dense(dim, use_bias=False, name="wv", dtype="float32")
        self.wo = tf.keras.layers.Dense(dim, use_bias=False, name="wo", dtype="float32")

    def build(self, input_shape: Any) -> None:
        for layer in (self.wq, self.wk, self.wv, self.wo):
            layer.build((None, None, self.dim))
        self.built = True

    def _split_heads(self, x: tf.Tensor) -> tf.Tensor:
        """``(batch, tokens, dim)`` to ``(batch, heads, tokens, head_dim)``."""
        shape = tf.shape(x)
        x = tf.reshape(x, (shape[0], shape[1], self.heads, self.head_dim))
        return tf.transpose(x, (0, 2, 1, 3))

    def call(self, x: tf.Tensor, valid: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """Attend among the ``valid`` tokens, a ``(batch, tokens)`` boolean tensor.

        Returns the output, shaped like ``x``, and the ``(batch, heads, tokens, tokens)``
        attention probabilities.
        """
        q, k, v = (self._split_heads(layer(x)) for layer in (self.wq, self.wk, self.wv))
        scores = tf.matmul(q, k, transpose_b=True) * (1.0 / math.sqrt(self.head_dim))
        scores = tf.where(valid[:, None, None, :], scores, scores.dtype.min)
        probabilities = tf.nn.softmax(scores, axis=-1)
        probabilities *= tf.cast(valid, scores.dtype)[:, None, :, None]
        attended = tf.transpose(tf.matmul(probabilities, v), (0, 2, 1, 3))
        output = self.wo(tf.reshape(attended, tf.shape(x)))
        return output, probabilities
