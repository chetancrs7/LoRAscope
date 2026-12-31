"""Encoders with random weights, small enough for unit tests, and inputs for them.

They cover each kind of input layer: convolutions (EEG), channel features (fNIRS) and brain
areas (fMRI).
"""

import dataclasses
import json

import numpy as np

from lorascope.encoder import EncoderConfig
from lorascope.encoder.input_layers import ConvConfig, InputConfig
from lorascope.encoder.model import EncoderModel
from lorascope.encoder.weight_mapping import TRANSFORMS, weight_mapping
from lorascope.encoder.weights import variable_paths

DIM, DEPTH, HEADS, REGISTERS = 16, 2, 2, 4
BATCH, TIMES = 2, 3

INPUTS = {
    "eeg": InputConfig(
        modality="eeg",
        sample_rate=100.0,
        patch_samples=20,
        projection="ConvStackPatchCnn",
        position_encoding="ChannelPositionEmbeddings",
        coordinate_scale=5.0,
        conv=ConvConfig((5, 3), (2, 2), (2, 1), groups=4, channels=8),
    ),
    "fnirs": InputConfig(
        modality="fnirs",
        sample_rate=5.0,
        patch_samples=10,
        projection="Mlp",
        position_encoding="ChannelFeatureEmbeddings",
        coordinate_scale=5.0,
        channels_per_patch=2,
    ),
    "fmri": InputConfig(
        modality="fmri",
        sample_rate=1.0,
        patch_samples=2,
        projection="PatchLayers",
        position_encoding="ChannelPositionEmbeddings",
        coordinate_scale=5.0,
        area_rank=4,
    ),
}
# Three cortical areas and a subcortical one, over 10 grayordinates. Index 10 is empty.
TABLES = {
    "patch_indices": np.array([[0, 1, 2], [3, 4, 10], [5, 6, 7], [8, 9, 10]], np.int32),
    "patch_centroids": np.linspace(-0.05, 0.05, 12, dtype=np.float32).reshape(4, 3),
    "n_cortical_patches": np.int32(3),
}
SPACES = {"eeg": 5, "fnirs": 3, "fmri": 4}


def write_checkpoint(path, modality, drop=(), extra=()):
    """A random checkpoint in the format of ``scripts/reference/dump_weights.py``."""
    config = EncoderConfig(
        model_name="test",
        model_revision="0" * 40,
        reference_commit="0" * 40,
        dim=DIM,
        depth=DEPTH,
        heads=HEADS,
        mlp_dim=24,
        n_register_tokens=REGISTERS,
        norm_eps=1e-5,
        group_norm_eps=1e-5,
        input=INPUTS[modality],
    )
    tables = TABLES if modality == "fmri" else {}
    model = EncoderModel(config, tables, name="encoder")
    model.build()
    shapes = {name: tuple(variable.shape) for name, variable in variable_paths(model).items()}
    rng = np.random.default_rng(0)
    arrays = {f"__table__/{modality}.{name}": table for name, table in tables.items()}
    for name, target in weight_mapping(config).items():
        # Each transform reverses axes, so it is its own inverse.
        value = rng.normal(0, 0.3, shapes[target.path]).astype(np.float32)
        arrays[name] = TRANSFORMS[target.transform](value)
    arrays |= {name: np.zeros(3, np.float32) for name in extra}

    values = dataclasses.asdict(config)
    values["modalities"] = {modality: values.pop("input")}
    del values["allow_tf32"], values["modalities"][modality]["modality"]
    arrays["__config__"] = np.array(json.dumps(values))
    np.savez(path, **{name: value for name, value in arrays.items() if name not in drop})
    return path


def make_inputs(modality):
    rng = np.random.default_rng(1)
    config = INPUTS[modality]
    channels = 10 if modality == "fmri" else SPACES[modality] * config.channels_per_patch
    shape = (BATCH, channels, TIMES * config.patch_samples)
    x = rng.standard_normal(shape, np.float32)
    if modality == "fmri":
        return {"x": x}
    positions = rng.uniform(-0.08, 0.08, (BATCH, SPACES[modality], 3)).astype(np.float32)
    return {"x": x, "channel_positions": np.repeat(positions, config.channels_per_patch, axis=1)}


def write_refs(folder):
    """The two files of Phase 1 that say which weights and reference code are in use."""
    (folder / "weights.meta.txt").write_text(
        f"model.safetensors sha256: {'a' * 64}\nhf_revision: {'0' * 40}\n"
    )
    (folder / "universal-brain.pin").write_text("0" * 40 + "\n")
