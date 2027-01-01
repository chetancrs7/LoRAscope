"""Centered kernel alignment: how similar two representations of the same examples are.

Kornblith et al., "Similarity of Neural Network Representations Revisited" (2019).
"""

from typing import Any, Literal

import tensorflow as tf

from lorascope.probes.activations import Activations

Kernel = Literal["linear", "rbf"]


def center(x: tf.Tensor) -> tf.Tensor:
    """Subtract the mean of every column."""
    return x - tf.reduce_mean(x, axis=0, keepdims=True)


def linear_cka(X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
    """``||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)`` with centered ``X`` and ``Y``.

    ``X`` is ``(n, d1)`` and ``Y`` is ``(n, d2)``: activations for the same n examples. The
    result is between 0 and 1. It is 1 if the two differ only by a rotation, a reflection, a
    scale or an offset, and 0 if one of them is constant.

    Unrelated representations do not give exactly 0 but about ``d / (n + d)``, so n should
    be much larger than d. The precision is that of the inputs. On recent GPUs, float32 is
    only precise if TF32 is off, and creating an ``Encoder`` turns it off.
    """
    return _linear_alignment(_linear_features(X), _linear_features(Y))


def rbf_cka(X: tf.Tensor, Y: tf.Tensor, sigma: float = 1.0) -> tf.Tensor:
    """CKA with the kernel ``exp(-distance^2 / (2 * width^2))``.

    The width is ``sigma`` times the median distance between two examples, separately for X
    and Y, as Kornblith et al. suggest. A fixed width would only make sense for one scale of
    activations. It needs memory for ``(n, n)`` matrices.
    """
    return _alignment(_rbf_features(X, sigma), _rbf_features(Y, sigma))


def cka_matrix(
    layer_activations_a: Activations,
    layer_activations_b: Activations,
    kernel: Kernel = "linear",
    sigma: float = 1.0,
) -> dict[str, Any]:
    """The CKA of every pair of layers that both dictionaries have.

    Returns ``layer_order``, the names in the order of the first dictionary; ``matrix``, where
    entry ``[i, j]`` compares layer i of ``a`` with layer j of ``b``; and ``per_layer``, its
    diagonal by name. The matrix is symmetric only if ``a`` and ``b`` are the same.
    """
    names = [name for name in layer_activations_a if name in layer_activations_b]
    if not names:
        raise ValueError("the two dictionaries have no layer in common")

    def features(x: tf.Tensor) -> tf.Tensor:
        return _linear_features(x) if kernel == "linear" else _rbf_features(x, sigma)

    align = _linear_alignment if kernel == "linear" else _alignment
    first = [features(layer_activations_a[name]) for name in names]
    second = [features(layer_activations_b[name]) for name in names]
    matrix = tf.stack([tf.stack([align(a, b) for b in second]) for a in first])
    return {
        "per_layer": {name: matrix[i, i] for i, name in enumerate(names)},
        "matrix": matrix,
        "layer_order": names,
    }


def _linear_features(x: tf.Tensor) -> tf.Tensor:
    """Centered, and scaled such that ``||X^T X||_F`` is 1. All zero for a constant ``x``."""
    x = center(tf.convert_to_tensor(x))
    x = tf.math.divide_no_nan(x, tf.norm(x))  # first, so that the next product cannot overflow
    return tf.math.divide_no_nan(x, tf.sqrt(tf.norm(tf.matmul(x, x, transpose_a=True))))


def _linear_alignment(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    # The (d1, d2) product has the same norm as the (n, n) kernels' and is much smaller.
    return tf.minimum(tf.reduce_sum(tf.square(tf.matmul(y, x, transpose_a=True))), 1)


def _rbf_features(x: tf.Tensor, sigma: float) -> tf.Tensor:
    """The centered kernel matrix, scaled to a Frobenius norm of 1."""
    x = center(tf.convert_to_tensor(x))
    norms = tf.reduce_sum(tf.square(x), axis=1)
    distances = norms[:, None] + norms[None, :] - 2 * tf.matmul(x, x, transpose_b=True)
    distances = tf.maximum(distances, 0)
    n = tf.shape(x)[0]
    # The diagonal is no distance between two examples: sorted to the front, it is left out.
    off_diagonal = tf.linalg.set_diag(distances, -tf.ones(n, x.dtype))
    ordered = tf.sort(tf.sqrt(tf.maximum(tf.reshape(off_diagonal, [-1]), 0)))[n:]
    middle = tf.size(ordered) // 2
    width = sigma * (ordered[middle - 1] + ordered[middle]) / 2
    kernel = tf.exp(-tf.math.divide_no_nan(distances, 2 * tf.square(width)))
    kernel = center(kernel)
    kernel -= tf.reduce_mean(kernel, axis=1, keepdims=True)
    return tf.math.divide_no_nan(kernel, tf.norm(kernel))


def _alignment(k: tf.Tensor, m: tf.Tensor) -> tf.Tensor:
    return tf.clip_by_value(tf.reduce_sum(k * m), 0, 1)
