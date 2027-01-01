"""Puts LoRA layers into an encoder.

The encoder's Keras model is a subclassed layer that calls its parts by attribute, not a
functional graph. So nothing has to be rebuilt or traced again to wrap a layer:
``inject_lora`` copies the encoder and replaces the attribute that holds the layer, for
example ``attention.wq``, before the copy is first used.
"""

import contextlib
from typing import Any, TypedDict

import numpy as np
import tensorflow as tf

from lorascope.encoder import Encoder
from lorascope.lora.config import LoRAConfig
from lorascope.lora.layer import LoRALinear


class TargetInfo(TypedDict):
    """One layer that LoRA can adapt."""

    module_path: str
    layer_name: str
    in_features: int
    out_features: int
    matches_target: bool


class ParameterCounts(TypedDict):
    """``total`` is ``trainable`` plus ``base_params_frozen``."""

    total: int
    trainable: int
    lora_params: int
    base_params_frozen: int


def match_targets(encoder: Encoder, config: LoRAConfig) -> dict[str, Any]:
    """The layers that ``config.target_modules`` selects, by path, in the encoder's order.

    An entry with a slash is a whole path. Any other entry is the last part of a path.
    """
    layers = dict(encoder.lora_targets())
    names = {path: path.rpartition("/")[2] for path in layers}
    wanted = set(config.target_modules)
    if missing := wanted - layers.keys() - set(names.values()):
        raise ValueError(
            f"the encoder has no LoRA targets {sorted(missing)}. "
            f"Names: {list(dict.fromkeys(names.values()))}. Paths: {list(layers)}"
        )
    return {path: layer for path, layer in layers.items() if {path, names[path]} & wanted}


def inject_lora(encoder: Encoder, config: LoRAConfig) -> Encoder:
    """A copy of ``encoder`` with a LoRA layer around every layer that ``config`` targets.

    Only the A and B matrices of the new layers are trainable. All other weights are frozen
    copies, so ``encoder`` itself is not modified, and stays as trainable as it was.

    ``ValueError`` if a target does not exist, and ``RuntimeError`` if ``encoder`` already
    has LoRA layers.
    """
    if any(isinstance(layer, LoRALinear) for _, layer in encoder.lora_targets()):
        raise RuntimeError("the encoder already has LoRA layers: inject into the original one")
    paths = list(match_targets(encoder, config))

    assert encoder.model is not None  # lora_targets() has checked this
    with tf.device(encoder.model.weights[0].value.device):  # keep a CPU encoder on the CPU
        adapted = encoder.copy()
        model: Any = adapted.model
        for variable in model.variables:
            variable.trainable = False
        layers = dict(adapted.lora_targets())
        for path in paths:
            *parents, name = path.split("/")
            with contextlib.ExitStack() as scopes:
                # Gives the new variables paths like encoder/block_0/attention/wq/A.
                for scope in (model.name, *parents):
                    scopes.enter_context(tf.keras.name_scope(scope))
                wrapper = LoRALinear(layers[path], config, name=name)
            _replace_layer(model, layers[path], wrapper)
    return adapted


def share_frozen_weights(adapted: Encoder, encoder: Encoder) -> None:
    """Make ``adapted`` use the frozen weights of ``encoder`` instead of its own copies.

    ``adapted`` must be what ``inject_lora`` or ``apply_adapter`` made from ``encoder``, and must
    not have computed anything yet. Many adapters for one encoder then only need memory for
    their A and B. Do not train or change either encoder's frozen weights afterwards: they are
    the same now.
    """
    assert adapted.model is not None and encoder.model is not None
    lora = {id(m) for layer in lora_layers(adapted).values() for m in (layer.A, layer.B)}
    copies = [variable for variable in adapted.model.weights if id(variable) not in lora]
    originals = encoder.model.weights
    if [v.path for v in copies] != [v.path for v in originals] or not all(
        np.array_equal(a, b) for a, b in zip(copies, originals, strict=True)
    ):
        raise ValueError("the adapted encoder was not made from this encoder")
    for copy, original in zip(copies, originals, strict=True):
        # The TensorFlow variable in the Keras one. Keras has no public way to replace it.
        copy._value = original._value


def _replace_layer(model: Any, old: Any, new: Any) -> None:
    """Make the part of ``model`` that holds the layer ``old`` hold ``new`` instead.

    Keras has no public way to do this in a layer that is already built, so its tracker,
    which lists the sublayers, is told directly.
    """
    for parent in model._flatten_layers():
        for name, value in vars(parent).items():
            if value is old:
                parent._tracker.replace_tracked_value("layers", old, new)
                setattr(parent, name, new)
                return
    raise ValueError(f"{old.name} is not a part of {model.name}")


def lora_layers(encoder: Encoder) -> dict[str, LoRALinear]:
    """The LoRA layers of an encoder by path. Empty if nothing was injected."""
    return {path: layer for path, layer in encoder.lora_targets() if isinstance(layer, LoRALinear)}


def list_targets(encoder: Encoder, config: LoRAConfig | None = None) -> list[TargetInfo]:
    """A summary of ``encoder.lora_targets()``.

    ``matches_target`` tells whether ``config`` selects the layer. Without ``config`` it
    tells whether the layer has been wrapped.
    """
    matching = lora_layers(encoder) if config is None else match_targets(encoder, config)
    targets: list[TargetInfo] = []
    for path, layer in encoder.lora_targets():
        base = layer.base_layer if isinstance(layer, LoRALinear) else layer
        in_features, out_features = base.kernel.shape
        targets.append(
            {
                "module_path": path,
                "layer_name": layer.name,
                "in_features": in_features,
                "out_features": out_features,
                "matches_target": path in matching,
            }
        )
    return targets


def count_trainable_params(encoder: Encoder) -> ParameterCounts:
    """How many numbers the encoder holds, and how many of them training would change."""

    def size(variables: list[Any]) -> int:
        return sum(int(variable.shape.num_elements()) for variable in variables)

    layers = lora_layers(encoder).values()
    assert encoder.model is not None
    total, trainable = size(encoder.model.weights), size(encoder.model.trainable_weights)
    return {
        "total": total,
        "trainable": trainable,
        "lora_params": size([matrix for layer in layers for matrix in (layer.A, layer.B)]),
        "base_params_frozen": total - trainable,
    }
