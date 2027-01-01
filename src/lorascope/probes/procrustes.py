"""Orthogonal Procrustes: how far two representations are apart after the best rotation."""

import tensorflow as tf

from lorascope.probes.activations import Activations
from lorascope.probes.cka import center


def best_rotation(X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
    """The orthogonal ``R``, a rotation or reflection, that minimizes ``||X R - Y||_F``.

    The singular vectors of ``X^T Y`` are only defined up to their signs. These always flip
    in pairs, one column of U with the same column of V, so they cancel in ``R = U V^T``.
    """
    with tf.device("CPU"):  # deterministic there, and quick enough for matrices this small
        _, u, v = tf.linalg.svd(tf.matmul(X, Y, transpose_a=True))
        return tf.matmul(u, v, transpose_b=True)


def procrustes_distance(X: tf.Tensor, Y: tf.Tensor) -> tf.Tensor:
    """``||X R - Y||_F / sqrt(n)`` for the best orthogonal ``R``, after centering.

    ``X`` and ``Y`` are ``(n, d)`` activations for the same n examples. The result is in the
    units of the activations: about the distance by which one example is off. It is 0 if the
    two differ only by a rotation, a reflection or an offset. Unlike CKA, it also grows when
    one of them is scaled.
    """
    x, y = center(tf.convert_to_tensor(X)), center(tf.convert_to_tensor(Y))
    return _root_mean_square(tf.matmul(x, best_rotation(x, y)) - y)


def spread(X: tf.Tensor) -> tf.Tensor:
    """The root mean square distance of the examples from their mean.

    Dividing a Procrustes distance by it makes layers with different scales comparable.
    """
    return _root_mean_square(center(tf.convert_to_tensor(X)))


def procrustes_per_layer(
    layer_activations_a: Activations, layer_activations_b: Activations
) -> dict[str, tf.Tensor]:
    """The distance for every layer that both dictionaries have."""
    return {
        name: procrustes_distance(values, layer_activations_b[name])
        for name, values in layer_activations_a.items()
        if name in layer_activations_b
    }


def _root_mean_square(x: tf.Tensor) -> tf.Tensor:
    return tf.norm(x) / tf.sqrt(tf.cast(tf.shape(x)[0], x.dtype))
