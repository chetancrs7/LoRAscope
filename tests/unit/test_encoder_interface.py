"""The public ``Encoder`` class, on small random checkpoints.

These tests need neither the released weights nor a GPU. They cover each kind of input
layer: convolutions (EEG), channel features (fNIRS) and brain areas (fMRI).
"""

import dataclasses
import json

import numpy as np
import pytest
import tensorflow as tf

from lorascope.encoder import Encoder, EncoderConfig
from lorascope.encoder.input_layers import INVALID, ConvConfig, InputConfig
from lorascope.encoder.model import EncoderModel
from lorascope.encoder.weight_mapping import TRANSFORMS, weight_mapping
from lorascope.encoder.weights import variable_paths

pytestmark = pytest.mark.unit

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


@pytest.fixture(scope="module", params=list(INPUTS))
def modality(request):
    return request.param


@pytest.fixture(scope="module")
def weights(modality, tmp_path_factory):
    return write_checkpoint(tmp_path_factory.mktemp("weights") / "encoder.npz", modality)


@pytest.fixture(scope="module")
def encoder(weights, modality):
    return Encoder(weights, modality)


def test_call_and_encode_return_the_same_tokens(encoder, modality):
    inputs = make_inputs(modality)
    tokens = encoder(inputs)
    assert tokens.shape == (BATCH, SPACES[modality] * TIMES, DIM)
    assert tokens.dtype == tf.float32
    np.testing.assert_array_equal(tokens, encoder.encode(inputs))
    assert np.abs(tokens).min(axis=(0, 1)).max() > 0


def test_layer_activations_have_the_requested_names_and_shapes(encoder, modality):
    inputs = make_inputs(modality)
    tokens = SPACES[modality] * TIMES
    layers = encoder.get_layer_activations(inputs, encoder.layer_names)
    assert list(layers) == [
        "input_projection",
        "embeddings",
        *(f"block_{i}{part}" for i in range(DEPTH) for part in ("/attention", "/mlp", "")),
        "output",
    ]
    assert {tuple(value.shape) for value in layers.values()} == {(BATCH, tokens, DIM)}
    np.testing.assert_array_equal(layers["output"], encoder(inputs))
    # Each block adds its attention and MLP outputs to what it received.
    stream = layers["embeddings"]
    for i in range(DEPTH):
        stream = stream + layers[f"block_{i}/attention"] + layers[f"block_{i}/mlp"]
        np.testing.assert_allclose(stream, layers[f"block_{i}"], atol=1e-5)

    some = encoder.get_layer_activations(inputs, ["block_1", "output"], include_registers=True)
    assert list(some) == ["block_1", "output"]
    assert some["block_1"].shape == (BATCH, tokens + REGISTERS, DIM)
    np.testing.assert_array_equal(some["block_1"][:, :tokens], layers["block_1"])


def test_attention_rows_sum_to_one(encoder, modality):
    maps = encoder.get_attention_maps(make_inputs(modality))
    length = SPACES[modality] * TIMES + REGISTERS
    assert list(maps) == [f"block_{i}" for i in range(DEPTH)]
    for probabilities in maps.values():
        assert probabilities.shape == (BATCH, HEADS, length, length)
        assert np.min(probabilities) >= 0
        np.testing.assert_allclose(np.sum(probabilities, axis=-1), 1, atol=1e-5)


def test_padding_is_ignored(encoder, modality):
    if modality == "fmri":
        pytest.skip("fMRI has no padded channels")
    inputs = make_inputs(modality)
    expected = encoder(inputs)
    extra = INPUTS[modality].channels_per_patch
    noise = np.ones_like(inputs["x"][:, :extra])
    padding = np.full_like(inputs["channel_positions"][:, :extra], INVALID)
    padded = {
        "x": np.concatenate([inputs["x"], noise], axis=1),
        "channel_positions": np.concatenate([inputs["channel_positions"], padding], axis=1),
    }
    output = encoder(padded)
    np.testing.assert_allclose(output[:, :-TIMES], expected, atol=1e-5)
    assert not np.any(output[:, -TIMES:])
    probabilities = encoder.get_attention_maps(padded)["block_0"].numpy()
    invalid = slice(-REGISTERS - TIMES, -REGISTERS)
    assert not np.any(probabilities[:, :, invalid])  # as queries
    assert not np.any(probabilities[..., invalid])  # as keys


def test_lora_targets_are_the_layers_in_use(encoder, modality):
    targets = dict(encoder.lora_targets())
    assert list(targets) == [
        f"block_{i}/attention/{name}" for i in range(DEPTH) for name in ("wq", "wk", "wv", "wo")
    ]
    inputs = make_inputs(modality)
    before = encoder(inputs).numpy()
    for path, layer in targets.items():
        assert isinstance(layer, tf.keras.layers.Dense)
        original = layer.kernel.numpy()
        layer.kernel.assign(original * 1.5)
        assert np.abs(encoder(inputs) - before).max() > 1e-6, path
        layer.kernel.assign(original)
    np.testing.assert_array_equal(encoder(inputs), before)


def test_summary_describes_the_encoder(encoder, modality):
    text = encoder.summary()
    for part in (modality, "2 blocks", "width 16", "2 heads", "block_1", "total"):
        assert part in text


def test_savedmodel_round_trip(encoder, modality, tmp_path):
    encoder.save(tmp_path / "model")
    loaded = Encoder.from_savedmodel(tmp_path / "model", modality)
    assert loaded.config == encoder.config
    inputs = make_inputs(modality)
    inputs["x"] = inputs["x"][:1, :, : INPUTS[modality].patch_samples + 1]  # another shape
    inputs = {name: value[:1] for name, value in inputs.items()}
    np.testing.assert_array_equal(loaded(inputs), encoder(inputs))
    names = encoder.layer_names
    for a, b in (
        (loaded.get_layer_activations(inputs, names), encoder.get_layer_activations(inputs, names)),
        (loaded.get_attention_maps(inputs), encoder.get_attention_maps(inputs)),
    ):
        assert a.keys() == b.keys()
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
    assert modality in loaded.summary()
    with pytest.raises(RuntimeError, match="weights file"):
        loaded.lora_targets()
    with pytest.raises(ValueError, match="holds an encoder for"):
        Encoder.from_savedmodel(tmp_path / "model", "meg")


def test_gradients_reach_the_lora_targets(encoder, modality):
    kernels = [layer.kernel.value for _, layer in encoder.lora_targets()]
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(encoder(make_inputs(modality)) ** 2)
    for gradient in tape.gradient(loss, kernels):
        assert np.abs(gradient).max() > 0


def test_config_overrides(weights, modality):
    shifted = Encoder(weights, modality, {"norm_eps": 1e-2})
    assert shifted.config.norm_eps == 1e-2
    with pytest.raises(ValueError, match="unknown settings"):
        Encoder(weights, modality, {"no_such_setting": 1})


def test_wrong_requests_are_rejected(encoder, weights, modality):
    inputs = make_inputs(modality)
    with pytest.raises(ValueError, match="unknown modality"):
        Encoder(weights, "ecg")
    with pytest.raises(ValueError, match="unknown layers"):
        encoder.get_layer_activations(inputs, ["block_9"])
    with pytest.raises(TypeError, match="not one string"):
        encoder.get_layer_activations(inputs, "block_0")
    with pytest.raises(ValueError, match="inputs need"):
        encoder(inputs | {"signal": inputs["x"]})
    with pytest.raises(ValueError, match="must be"):
        encoder(inputs | {"x": inputs["x"][0]})
    if modality == "fmri":
        with pytest.raises(ValueError, match="do not fit"):
            encoder(inputs | {"sample_times": np.zeros((BATCH, 1, 2))})
    else:
        with pytest.raises(ValueError, match="inputs need"):
            encoder(inputs["x"])
        with pytest.raises(ValueError, match="do not fit"):
            encoder(inputs | {"channel_positions": inputs["channel_positions"][:, 1:]})


def test_misread_channel_features_are_rejected(tmp_path):
    encoder = Encoder(write_checkpoint(tmp_path / "encoder.npz", "fnirs"), "fnirs")
    inputs = make_inputs("fnirs")
    regions = np.ones((*inputs["x"].shape[:2], 2), np.float32)
    encoder(inputs | {"channel_regions": regions})
    for code in (105, 2.5, -2):
        with pytest.raises(ValueError, match="region codes"):
            encoder(inputs | {"channel_regions": regions * code})
    with pytest.raises(ValueError, match="type codes"):
        encoder(inputs | {"channel_types": regions[..., :1] * 10})
    with pytest.raises(ValueError, match="pairs"):
        encoder({name: value[:, 1:] for name, value in inputs.items()})
    inputs["channel_positions"][:, 0] += 0.01
    with pytest.raises(ValueError, match="same position"):
        encoder(inputs)


@pytest.mark.parametrize("change", [{"drop": ["encoder.norm.weight"]}, {"extra": ["encoder.new"]}])
def test_incomplete_or_unknown_weights_are_rejected(change, tmp_path):
    path = write_checkpoint(tmp_path / "encoder.npz", "fnirs", **change)
    with pytest.raises(ValueError, match="does not match the checkpoint tensors"):
        Encoder(path, "fnirs")
