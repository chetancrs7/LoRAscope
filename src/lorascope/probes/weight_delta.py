"""The structure of what an adapter adds to the weights. No data and no forward pass needed."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import tensorflow as tf

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, lora_layers


def block_of(module_path: str) -> str:
    """The part of the encoder that a module is in: ``block_<i>``, or ``input``."""
    return module_path.split("/")[0]


def delta_per_module(
    encoder: Encoder, aggregate: Literal["sum", "mean"] = "sum"
) -> dict[str, dict[str, Any]]:
    """Describe the weight change ``lora_delta()`` of every LoRA layer in ``encoder``.

    ``modules`` has, by module path:

    - ``frobenius_norm``: the overall size of the change
    - ``svd_spectrum``: its singular values, largest first. There are ``rank`` of them, because
      a product of A and B has no others.
    - ``rank`` and ``scaling``: the settings of the layer

    ``block_importance`` is the sum, or the mean, of the norms in each block. The patch
    projection counts as the block ``input``.
    """
    layers = lora_layers(encoder)
    if not layers:
        raise ValueError("the encoder has no LoRA layers")
    modules: dict[str, Any] = {}
    norms: dict[str, list[float]] = {}
    for path, layer in layers.items():
        delta = layer.lora_delta()
        with tf.device("CPU"):
            spectrum = tf.linalg.svd(delta, compute_uv=False)[: layer.rank].numpy()
        norm = float(tf.norm(delta))
        modules[path] = {
            "frobenius_norm": norm,
            "svd_spectrum": spectrum,
            "rank": layer.rank,
            "scaling": layer.scaling,
        }
        norms.setdefault(block_of(path), []).append(norm)
    combine = np.sum if aggregate == "sum" else np.mean
    return {
        "modules": modules,
        "block_importance": {block: float(combine(values)) for block, values in norms.items()},
    }


def delta_similarity_across_adapters(adapters: Sequence[LoRAAdapter]) -> dict[str, Any]:
    """The cosine similarity of the weight changes of every pair of adapters.

    1 is the same direction, 0 is unrelated, and -1 is opposite. Returns:

    - ``adapters``: the names, in the order of all rows and columns
    - everything that ``delta_similarity`` returns

    ``ValueError`` if the adapters were made for different encoder weights or have no module
    in common.
    """
    if len({adapter.encoder_sha for adapter in adapters}) != 1:
        raise ValueError("the adapters must be made for the same encoder weights")
    return {
        "adapters": [adapter.name for adapter in adapters],
        **delta_similarity([adapter.deltas() for adapter in adapters]),
    }


def delta_similarity(deltas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The same for weight changes that are given by module path, one mapping per adapter.

    - ``matrix``: ``(adapters, adapters)``, with all shared modules as one long vector
    - ``modules``: the same matrix for each shared module
    - ``summary``: for each module, the mean over all pairs of different adapters

    A module is shared if all adapters change it and it has the same shape in all of them.
    The patch projections of different modalities therefore never are. A change that is zero
    has no direction, so its similarities are NaN. ``ValueError`` if no module is shared.
    """
    shared = [
        path
        for path, first in deltas[0].items()
        if all(path in other and other[path].shape == first.shape for other in deltas)
    ]
    if not shared:
        raise ValueError("the adapters have no module in common")

    products = {}
    for path in shared:
        rows = np.stack([delta[path].ravel() for delta in deltas])
        products[path] = rows @ rows.T
    modules = {path: _cosines(product) for path, product in products.items()}
    pairs = ~np.eye(len(deltas), dtype=bool)
    return {
        "matrix": _cosines(np.sum(list(products.values()), axis=0)),
        "modules": modules,
        "summary": {
            path: float(values[pairs].mean()) if len(deltas) > 1 else None
            for path, values in modules.items()
        },
    }


def _cosines(products: Any) -> Any:
    norms = np.sqrt(np.diag(products))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip(products / np.outer(norms, norms), -1, 1)
