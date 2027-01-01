"""Reads the ``.npz`` that ``scripts/reference/dump_weights.py`` writes.

The file holds the PyTorch checkpoint under its original names, a JSON configuration, and
tables that the reference computes from brain atlases. Nothing here needs PyTorch.
"""

import dataclasses
import json
import os
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from lorascope.encoder.input_layers import ConvConfig, InputConfig, Tables
from lorascope.encoder.model import EncoderConfig, EncoderModel
from lorascope.encoder.weight_mapping import TRANSFORMS, weight_mapping

WeightsPath = str | os.PathLike[str]


def config_from_dict(values: Mapping[str, Any]) -> EncoderConfig:
    """Rebuild a configuration from ``dataclasses.asdict``, or from its JSON form."""
    settings = dict(values["input"])
    if settings.get("conv") is not None:
        conv: dict[str, Any] = {
            k: tuple(v) if isinstance(v, list) else v for k, v in settings["conv"].items()
        }
        settings["conv"] = ConvConfig(**conv)
    return EncoderConfig(**{**values, "input": InputConfig(**settings)})


def list_modalities(path: WeightsPath) -> list[str]:
    """The modalities that a weights file has an input layer for."""
    with np.load(path) as file:
        return sorted(json.loads(str(file["__config__"]))["modalities"])


def load_config(
    path: WeightsPath, modality: str, overrides: Mapping[str, Any] | None = None
) -> EncoderConfig:
    """The encoder settings for ``modality``. ``overrides`` replaces fields of
    ``EncoderConfig`` or ``InputConfig`` by name."""
    with np.load(path) as file:
        values = json.loads(str(file["__config__"]))
    modalities = values.pop("modalities")
    if modality not in modalities:
        raise ValueError(f"unknown modality {modality!r}, expected one of {sorted(modalities)}")
    config = config_from_dict({**values, "input": {"modality": modality, **modalities[modality]}})

    overrides = dict(overrides or {})
    own = {f.name for f in dataclasses.fields(EncoderConfig)} - {"input"}
    inner = {f.name for f in dataclasses.fields(InputConfig)} - {"modality"}
    if unknown := overrides.keys() - own - inner:
        raise ValueError(f"unknown settings {sorted(unknown)}, expected some of {own | inner}")
    inner_config = dataclasses.replace(
        config.input, **{k: v for k, v in overrides.items() if k in inner}
    )
    return dataclasses.replace(
        config, input=inner_config, **{k: v for k, v in overrides.items() if k in own}
    )


def load_tables(path: WeightsPath, modality: str) -> Tables:
    """The atlas tables of ``modality``: none for EEG, MEG and fNIRS."""
    prefix = f"__table__/{modality}."
    with np.load(path) as file:
        return {
            name.removeprefix(prefix): file[name] for name in file.files if name.startswith(prefix)
        }


def checkpoint_names(names: Iterable[str], modality: str) -> set[str]:
    """The checkpoint tensors that an encoder for ``modality`` uses: the shared ones and
    those of its own input layer."""
    return {
        name
        for name in names
        if not name.startswith("__")
        and (not name.startswith("tokenizers.") or name.startswith(f"tokenizers.{modality}."))
    }


def variable_paths(model: EncoderModel) -> dict[str, Any]:
    """The variables of a built model, by their path inside it."""
    return {variable.path.split("/", 1)[1]: variable for variable in model.variables}


def load_weights(model: EncoderModel, path: WeightsPath) -> None:
    """Copy the checkpoint into a built model.

    Raises ``ValueError`` unless every tensor is used exactly once and every variable is set.
    """
    mapping = weight_mapping(model.config)
    variables = variable_paths(model)
    with np.load(path) as file:
        _check_same(
            "checkpoint tensors", checkpoint_names(file.files, model.config.input.modality), mapping
        )
        _check_same("variables", variables, [target.path for target in mapping.values()])
        for name, target in mapping.items():
            variable = variables[target.path]
            value = TRANSFORMS[target.transform](file[name])
            if value.shape != tuple(variable.shape) or value.dtype != np.float32:
                raise ValueError(
                    f"{name} is {value.dtype}{value.shape} after its {target.transform!r} "
                    f"transform, but {target.path} is float32{tuple(variable.shape)}"
                )
            variable.assign(value)


def _check_same(what: str, existing: Iterable[str], mapped: Iterable[str]) -> None:
    existing, mapped = sorted(existing), sorted(mapped)
    if existing != mapped:
        raise ValueError(
            f"the weight mapping does not match the {what}: "
            f"unmapped {sorted(set(existing) - set(mapped))}, "
            f"nonexistent {sorted(set(mapped) - set(existing))}, "
            f"mapped twice {sorted({name for name in mapped if mapped.count(name) > 1})}"
        )
