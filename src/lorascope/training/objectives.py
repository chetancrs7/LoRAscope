"""What an adapter learns: to fill in masked parts of a recording.

The arrays here are divided like the encoder's tokens. A token covers one space (a channel or
an fNIRS pair) and one time patch, and tokens are ordered by space, then by time.
"""

from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import tensorflow as tf
from sklearn.metrics import roc_auc_score

Array = npt.NDArray[Any]


class MaskedReconstruction:
    """Self-supervised reconstruction of masked encoder inputs.

    ``mask`` replaces some patches by zeros, which is the median of the scaled signals. There is
    no learned mask token, because only LoRA variables may be trained. The masked tokens keep
    their position and time, so the encoder knows what is missing. The loss compares

    - ``latent_space``: the adapted encoder's output for the masked window with the frozen
      encoder's output for the complete window, or
    - ``input_space``: the signal itself with a prediction from the adapted encoder's output.
      ``fit_readout`` fits the linear map for this prediction before training. It then stays
      fixed.

    Only masked tokens count.
    """

    def __init__(
        self,
        mask_ratio: float,
        mask_strategy: Literal["random", "contiguous_blocks"],
        loss: Literal["mse", "smooth_l1"],
        space: Literal["latent_space", "input_space"] = "latent_space",
        block_tokens: int = 4,
    ) -> None:
        self.mask_ratio = mask_ratio
        self.mask_strategy = mask_strategy
        self.loss = loss
        self.space = space
        self.block_tokens = block_tokens
        self._readout: tuple[Array, Array] | None = None

    def mask(
        self, x: Array, rng: np.random.Generator, valid: Array | None = None
    ) -> tuple[Array, Array]:
        """Mask patches of ``(windows, spaces, times, samples)``.

        Returns the masked copy and the ``(count, 2)`` indices of the masked tokens: the window,
        and the token in the encoder's order. In each window, ``mask_ratio`` of the tokens are
        masked, rounded to whole blocks. ``valid``, of shape ``(windows, spaces)``, leaves out
        the padded channels.

        A block covers ``block_tokens`` consecutive time patches of one channel, or all of them
        if the window is shorter. ``random`` masks single tokens.
        """
        windows, spaces, times = x.shape[:3]
        if valid is None:
            valid = np.ones((windows, spaces), bool)
        length = 1 if self.mask_strategy == "random" else min(self.block_tokens, times)
        slots = times // length  # places for blocks that cannot overlap
        order = rng.random((windows, spaces, slots))
        order[~valid] = np.inf
        ranks = order.reshape(windows, -1).argsort(axis=1).argsort(axis=1)
        available = valid.sum(axis=1)
        blocks = np.round(self.mask_ratio * available * times / length)
        # At least one block, but never the whole window.
        blocks = np.minimum(np.maximum(blocks, 1), available * slots - 1)
        chosen = (ranks < blocks[:, None]).reshape(windows, spaces, slots)

        offsets = rng.integers(0, times - slots * length + 1, size=(windows, spaces))
        window, space, slot = np.nonzero(chosen)
        starts = offsets[window, space] + slot * length
        masked = np.zeros((windows, spaces, times), bool)
        for i in range(length):
            masked[window, space, starts + i] = True
        indices = np.argwhere(masked.reshape(windows, -1)).astype(np.int32)
        return np.where(masked[..., None], np.zeros((), x.dtype), x), indices

    def fit_readout(self, tokens: Array, patches: Array, ridge: float = 1e-3) -> None:
        """Fit the frozen map from ``(n, dim)`` complete tokens to their ``(n, samples)``."""
        z, y = tokens.astype(np.float64), patches.astype(np.float64)
        z_mean, y_mean = z.mean(axis=0), y.mean(axis=0)
        z = z - z_mean
        gram = z.T @ z
        gram += ridge * np.trace(gram) / len(gram) * np.eye(len(gram))
        kernel = np.linalg.solve(gram, z.T @ (y - y_mean))
        self._readout = kernel.astype(np.float32), (y_mean - z_mean @ kernel).astype(np.float32)

    def predict(self, tokens: tf.Tensor) -> tf.Tensor:
        """What is compared with the target, from the adapted encoder's output."""
        if self.space == "latent_space":
            return tokens
        if self._readout is None:
            raise RuntimeError("call fit_readout before using input_space")
        kernel, bias = self._readout
        return tf.matmul(tokens, kernel) + bias

    def compute_loss(self, target: tf.Tensor, pred: tf.Tensor, mask_indices: tf.Tensor) -> Any:
        """The mean over all values of the masked tokens."""
        error = tf.gather_nd(pred, mask_indices) - tf.gather_nd(target, mask_indices)
        if self.loss == "mse":
            return tf.reduce_mean(tf.square(error))
        size = tf.abs(error)
        return tf.reduce_mean(tf.where(size < 1.0, 0.5 * tf.square(error), size - 0.5))


class AuxLinearHead:
    """Optional classifier on the mean output token. It is a diagnostic, not an objective.

    It shows how well the available labels can be read from the output while an adapter
    trains. No gradient flows back from it, so it cannot influence the adapter.
    """

    def __init__(self, dim: int, n_classes: int, lr: float) -> None:
        self.layer = tf.keras.layers.Dense(n_classes, kernel_initializer="zeros", name="aux_head")
        self.layer.build((None, dim))
        self.optimizer = tf.keras.optimizers.Adam(lr)
        self.optimizer.build(self.layer.trainable_variables)

    @property
    def variables(self) -> list[Any]:
        return [*self.layer.variables, *self.optimizer.variables]

    def logits(self, tokens: tf.Tensor) -> tf.Tensor:
        """Class scores from ``(batch, tokens, dim)``. Invalid tokens are zero and left out."""
        tokens = tf.stop_gradient(tokens)
        count = tf.reduce_sum(tf.cast(tf.reduce_any(tokens != 0.0, -1), tf.float32), axis=1)
        return self.layer(tf.reduce_sum(tokens, axis=1) / tf.maximum(count, 1.0)[:, None])

    def train_step(self, tokens: tf.Tensor, labels: tf.Tensor) -> None:
        with tf.GradientTape() as tape:
            losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels, self.logits(tokens))
            loss = tf.reduce_mean(losses)
        variables = self.layer.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables, strict=True))

    @staticmethod
    def scores(logits: Array, labels: Array) -> dict[str, float]:
        """Accuracy and AUC, averaged over pairs of one class against the others."""
        shifted = logits - logits.max(axis=1, keepdims=True)
        shares = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        present = [k for k in range(logits.shape[1]) if 0 < np.sum(labels == k) < len(labels)]
        scores = {"accuracy": float(np.mean(logits.argmax(axis=1) == labels))}
        if present:
            aucs = [roc_auc_score(labels == k, shares[:, k]) for k in present]
            scores["auc"] = float(np.mean(aucs))
        return scores


def split_batches(
    dataset: tf.data.Dataset, batch_size: int, rng: np.random.Generator, start: int = 0
) -> Iterator[Any]:
    """Endless random batches of ``dataset``, whose order depends only on ``rng``.

    Every epoch has a new order and leaves out the incomplete last batch. ``start`` skips that
    many batches, so that a resumed run gets the batches that it would have got anyway.
    """
    count = int(dataset.cardinality())
    per_epoch = count // batch_size
    if per_epoch < 1:
        raise ValueError(f"{count} windows are not enough for a batch of {batch_size}")
    skipped_epochs, skipped_batches = divmod(start, per_epoch)
    rng.integers(2**31, size=skipped_epochs)
    while True:
        seed = int(rng.integers(2**31))
        epoch = dataset.shuffle(count, seed=seed, reshuffle_each_iteration=False)
        yield from epoch.batch(batch_size, drop_remainder=True).skip(skipped_batches)
        skipped_batches = 0
