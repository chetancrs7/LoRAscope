"""Layer ablation: which blocks' adapters cause the change of the representation.

All other probes only compare. This one intervenes: it switches off the adapter in one block
and measures how much of the change disappears.
"""

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import tensorflow as tf

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, apply_adapter, lora_layers
from lorascope.probes.activations import (
    Activations,
    count_times,
    layer_activations,
    pool_tokens,
    select_tokens,
    valid_tokens,
)
from lorascope.probes.cka import Kernel, linear_cka, rbf_cka
from lorascope.probes.config import LinearProbeConfig
from lorascope.probes.linear_probe import probe_all_layers
from lorascope.probes.weight_delta import block_of

#: The layer index that stands for the patch projection, which comes before block 0.
INPUT = -1


def block_name(index: int) -> str:
    return "input" if index == INPUT else f"block_{index}"


def adapted_blocks(encoder: Encoder) -> list[int]:
    """The indices of all blocks with LoRA layers."""
    names = {block_of(path) for path in lora_layers(encoder)}
    return [i for i in range(INPUT, encoder.config.depth) if block_name(i) in names]


@contextlib.contextmanager
def ablated(encoder: Encoder, layer_indices: Sequence[int]) -> Iterator[None]:
    """Within this context, the LoRA layers in these blocks have no effect.

    Their B is zero and gets its exact values back at the end, also after an exception.
    """
    if missing := set(layer_indices) - set(adapted_blocks(encoder)):
        raise ValueError(f"no LoRA layers in {[block_name(i) for i in sorted(missing)]}")
    names = {block_name(i) for i in layer_indices}
    matrices = [layer.B for path, layer in lora_layers(encoder).items() if block_of(path) in names]
    saved = [matrix.numpy() for matrix in matrices]
    try:
        for matrix in matrices:
            matrix.assign(tf.zeros_like(matrix))
        yield
    finally:
        for matrix, values in zip(matrices, saved, strict=True):
            matrix.assign(values)


def ablate_adapter_at_layer(
    encoder: Encoder,
    adapter: LoRAAdapter | None,
    layer_indices: Sequence[int],
    inputs: Mapping[str, Any],
    layer_names: Sequence[str] | None = None,
) -> dict[str, tf.Tensor]:
    """The activations with the adapter switched off in the blocks ``layer_indices``.

    ``encoder`` is the frozen encoder. If it already has LoRA layers, pass None as the
    ``adapter`` to use their weights. All layers are returned unless ``layer_names`` says
    otherwise.
    """
    adapted = _adapted(encoder, adapter)
    with ablated(adapted, layer_indices):
        return layer_activations(adapted, inputs, layer_names or adapted.layer_names)


def ablation_effect(
    encoder: Encoder,
    adapter: LoRAAdapter | None,
    base_activations: Activations,
    inputs: Mapping[str, Any],
    layer_indices: Sequence[int],
    probe_layer_names: Sequence[str],
    *,
    kernel: Kernel = "linear",
    sigma: float = 1.0,
    max_tokens: int | None = None,
    labels: Any = None,
    labelled_inputs: Mapping[str, Any] | None = None,
    linear_probe: LinearProbeConfig | None = None,
) -> dict[str, Any]:
    """Switch off the adapter in one block at a time.

    ``encoder`` and ``adapter`` are as in ``ablate_adapter_at_layer``. ``base_activations``
    are the ``(windows, tokens, dim)`` activations of the frozen encoder for ``inputs``.

    ``per_ablated_layer`` has, for each index:

    - ``cka_delta_by_layer``: for each probed layer, how much closer the ablation brings it
      to the frozen encoder: its CKA with the block switched off, minus that with the whole
      adapter. The larger it is, the more of the change this block causes. It is 0 for layers
      that come before the block.
    - ``cka_delta``: the mean of these
    - ``probe_delta``: the change of the linear probe's accuracy, averaged over the probed
      layers. None without ``labels``. These belong to ``labelled_inputs``, or to ``inputs``
      if that is not given: a few windows are enough for CKA but not for a classifier.
    """
    adapted = _adapted(encoder, adapter)
    names = list(probe_layer_names)
    valid = valid_tokens(layer_activations(adapted, inputs, ["output"])["output"])
    base = select_tokens({name: base_activations[name] for name in names}, valid, max_tokens)
    settings = linear_probe or LinearProbeConfig()
    labelled_inputs = inputs if labelled_inputs is None else labelled_inputs

    def measure() -> tuple[dict[str, float], float | None]:
        now = select_tokens(layer_activations(adapted, inputs, names), valid, max_tokens)
        cka = {
            name: float(
                linear_cka(base[name], now[name])
                if kernel == "linear"
                else rbf_cka(base[name], now[name], sigma)
            )
            for name in names
        }
        if labels is None:
            return cka, None
        activations = layer_activations(adapted, labelled_inputs, [*names, "output"])
        real, times = valid_tokens(activations["output"]), count_times(adapted, labelled_inputs)
        pooled = {
            name: pool_tokens(activations[name], settings.pooling, times, real) for name in names
        }
        result = probe_all_layers(pooled, labels, names, settings.C, settings.cv_folds)
        scores = list(result["per_layer"].values())
        return cka, float(np.mean(scores)) if scores else None

    full_cka, full_accuracy = measure()
    effects = {}
    for index in layer_indices:
        with ablated(adapted, [index]):
            cka, accuracy = measure()
        by_layer = {name: cka[name] - full_cka[name] for name in names}
        known = accuracy is not None and full_accuracy is not None
        effects[index] = {
            "cka_delta": float(np.mean(list(by_layer.values()))),
            "cka_delta_by_layer": by_layer,
            "probe_delta": accuracy - full_accuracy if known else None,  # type: ignore[operator]
        }
    return {"per_ablated_layer": effects, "cka": full_cka, "accuracy": full_accuracy}


def _adapted(encoder: Encoder, adapter: LoRAAdapter | None) -> Encoder:
    has_layers = bool(lora_layers(encoder))
    if adapter is None:
        if not has_layers:
            raise ValueError("the encoder has no LoRA layers, so an adapter is needed")
        return encoder
    if has_layers:
        raise ValueError("pass the frozen encoder, or None as the adapter")
    return apply_adapter(encoder, adapter)
