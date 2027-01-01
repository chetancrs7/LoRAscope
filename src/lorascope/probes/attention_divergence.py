"""Jensen-Shannon divergence: how much an adapter changes where the encoder attends."""

from typing import Any, Literal

import tensorflow as tf

from lorascope.probes.activations import Activations

#: Keeps the division defined where both probabilities are 0.
EPSILON = 1e-12


def jensen_shannon_divergence(P: tf.Tensor, Q: tf.Tensor, axis: int = -1) -> tf.Tensor:
    """``(KL(P || M) + KL(Q || M)) / 2`` with ``M = (P + Q) / 2``, in nats.

    ``P`` and ``Q`` sum to 1 along ``axis``, which the result no longer has. It is 0 for equal
    distributions and ln 2, about 0.693, for distributions that never overlap. SciPy's
    ``jensenshannon`` returns the square root of this.

    The logarithms are written in terms of ``r = (P - M) / M``. For the small changes that an
    adapter makes, ``log(P / M)`` itself would lose most digits in float32.
    """
    total = P + Q
    r = (P - Q) / (total + EPSILON)
    terms = tf.math.xlog1py(1 + r, r) + tf.math.xlog1py(1 - r, -r)
    return tf.maximum(tf.reduce_sum(total * terms, axis=axis) / 4, 0)


def attention_divergence_per_layer(
    base_attn: Activations,
    adapter_attn: Activations,
    reduce: Literal["mean", "per_head"] = "mean",
) -> dict[str, Any]:
    """Compare two results of ``Encoder.get_attention_maps`` for the same windows.

    ``per_head`` has a ``(heads,)`` tensor per layer: the divergence, averaged over windows
    and tokens. ``per_layer`` has the same if ``reduce`` is ``per_head``, and otherwise the
    mean over the heads. The rows of invalid tokens are zero and are left out.
    """
    per_head = {}
    for name, base in base_attn.items():
        if name not in adapter_attn:
            continue
        divergence = jensen_shannon_divergence(base, adapter_attn[name])
        valid = tf.cast(tf.reduce_any(base > 0, axis=-1), divergence.dtype)
        per_head[name] = tf.math.divide_no_nan(
            tf.reduce_sum(divergence * valid, axis=(0, 2)), tf.reduce_sum(valid, axis=(0, 2))
        )
    if reduce == "per_head":
        return {"per_layer": per_head, "per_head": per_head}
    means = {name: tf.reduce_mean(values) for name, values in per_head.items()}
    return {"per_layer": means, "per_head": per_head}
