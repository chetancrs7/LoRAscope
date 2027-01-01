"""Linear probing: how well the labels can be read from each layer.

This is a diagnostic of the representation. It never influences the training, and a high
accuracy does not show that the encoder uses the information. See docs/probes.md for what
the labels of each condition can and cannot tell.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from lorascope.probes.activations import pool_tokens

Array = npt.NDArray[Any]


class LinearProbe:
    """A logistic regression on activations, standardized first unless told otherwise."""

    def __init__(self, C: float = 1.0, max_iter: int = 200, standardize: bool = True) -> None:
        steps = [StandardScaler()] if standardize else []
        # scikit-learn 1.10 replaced its own setting C by alpha, which is 1 / C.
        classifier = LogisticRegression(alpha=1 / C, max_iter=max_iter)
        #: The scikit-learn model. Its scaling is fitted on the training data only.
        self.model: Pipeline = make_pipeline(*steps, classifier)

    def fit(self, X: Array, y: Array) -> Self:
        self.model.fit(X, y)
        return self

    def score(self, X: Array, y: Array) -> float:
        """The accuracy: the share of rows that get their right label."""
        return float(self.model.score(X, y))

    def cross_validate(self, X: Array, y: Array, folds: int) -> float:
        """The mean accuracy on held-out folds. ``fit`` is not needed first.

        Each fold has all classes in proportion, and takes the rows of a class in their order.
        Neighbouring windows are alike, so shuffling them would make the result too good.
        """
        return float(np.mean(cross_val_score(self.model, X, y, cv=folds)))


def probe_all_layers(
    layer_activations: Mapping[str, Any],
    labels: Array | None,
    layer_names: Sequence[str],
    C: float = 1.0,
    cv_folds: int = 3,
    *,
    pooling: Literal["mean", "last"] = "mean",
    times: int | None = None,
) -> dict[str, Any]:
    """Cross-validate a ``LinearProbe`` on every layer.

    The activations are ``(windows, tokens, dim)``, which ``pool_tokens`` turns into one
    vector per window, or already ``(windows, dim)``. Returns:

    - ``per_layer``: the mean accuracy by layer, and ``best_layer``, the first of the best
    - ``chance``: the accuracy of always answering with the most frequent label
    - ``probes``: by layer, a ``LinearProbe`` fitted on all windows

    Without labels, or with too few of them, the result is an empty ``per_layer``, with
    ``skipped`` set to True and the ``reason``.
    """
    if labels is None:
        return {"per_layer": {}, "skipped": True, "reason": "no labels"}
    labels = np.asarray(labels)
    counts = np.unique(labels, return_counts=True)[1]
    if len(counts) < 2 or counts.min() < cv_folds:
        reason = f"every one of at least 2 labels needs {cv_folds} windows, found {counts.tolist()}"
        return {"per_layer": {}, "skipped": True, "reason": reason}

    accuracy, probes = {}, {}
    for name in layer_names:
        values = layer_activations[name]
        if len(values.shape) == 3:
            values = pool_tokens(tf.convert_to_tensor(values), pooling, times)
        x = np.asarray(values, np.float64)
        accuracy[name] = LinearProbe(C).cross_validate(x, labels, cv_folds)
        probes[name] = LinearProbe(C).fit(x, labels)
    return {
        "per_layer": accuracy,
        "best_layer": max(accuracy, key=lambda name: accuracy[name]),
        "chance": float(counts.max() / counts.sum()),
        "probes": probes,
        "skipped": False,
    }
