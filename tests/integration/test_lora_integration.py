"""LoRA on the released weights, on real recordings, on the GPU.

fNIRS has the smallest encoder and runs everything. The other conditions check that adapters
start without any effect, because their patch projections differ.
"""

import numpy as np
import pytest
import tensorflow as tf

from lorascope.lora import (
    AdapterRegistry,
    LoRAAdapter,
    apply_adapter,
    count_trainable_params,
    inject_lora,
    list_targets,
    load_lora_config,
    lora_layers,
)
from tests import data_tools
from tests.parity_tools import REFS, get_encoder, max_abs_diff, require_weights

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

SMALLEST = "fnirs_walking"
ATTENTION = [f"block_{i}/attention/{name}" for i in range(6) for name in ("wq", "wk", "wv", "wo")]


def config_of(name):
    return load_lora_config(data_tools.ROOT / f"configs/lora/{name}.yaml")


def encoder_of(condition):
    return get_encoder(data_tools.config_of(condition).modality, "GPU")


@pytest.fixture(scope="module")
def frozen():
    return encoder_of(SMALLEST)


@pytest.fixture(scope="module")
def inputs(frozen):
    return data_tools.batch(SMALLEST, "train", 2)


@pytest.fixture
def adapted(frozen):
    return inject_lora(frozen, config_of("default"))


def run(encoder, inputs):
    with tf.device("GPU"):
        output = encoder(inputs)
    assert output.device.endswith("GPU:0")
    return output.numpy()


def perturb(encoder, scale=1e-3, seed=0):
    """What a first training step would do: B is no longer zero."""
    rng = np.random.default_rng(seed)
    for layer in lora_layers(encoder).values():
        layer.B.assign(rng.normal(0, scale, layer.B.shape))


def test_encoder_with_lora_matches_frozen_at_init(frozen, adapted, inputs, record_property):
    difference = max_abs_diff(run(adapted, inputs), run(frozen, inputs))
    record_property("max_abs_diff", difference)
    assert difference < 1e-6
    assert difference == 0  # stricter: the added path is exactly zero

    assert [path for path, _ in adapted.lora_targets()] == ATTENTION
    assert all(target["matches_target"] for target in list_targets(adapted))
    for _, layer in adapted.lora_targets():
        assert all(v.value.device.endswith("GPU:0") for v in (*layer.base_layer.weights, layer.B))


@pytest.mark.parametrize("condition", list(data_tools.CONFIGS))
def test_condition_adapters_have_no_effect_at_init(condition, record_property):
    encoder = encoder_of(condition)
    batch = data_tools.batch(condition, "train", 1)
    before = run(encoder, batch)
    adapted = inject_lora(encoder, config_of(condition))
    assert [path for path, _ in adapted.lora_targets()] == ["input/patch_projection", *ATTENTION]
    difference = max_abs_diff(run(adapted, batch), before)
    record_property("max_abs_diff", difference)
    assert difference == 0
    perturb(adapted)
    assert max_abs_diff(run(adapted, batch), before) > 1e-5
    np.testing.assert_array_equal(run(encoder, batch), before)


def test_lora_share_of_the_parameters(record_property):
    """Under 1% of the published encoder, but about 3% of the part that one modality uses.

    The published encoder holds the input layers of all five modalities, and fMRI's alone is
    95% of it. ``Encoder`` loads the shared blocks and one input layer. For all modalities
    but fMRI that leaves 1.6 to 1.9 million parameters, of which 49,152 are more than 1%.
    """
    with np.load(require_weights()) as file:
        published = sum(file[name].size for name in file.files if not name.startswith("__"))
    assert published == 46_131_310
    for modality in ("eeg", "meg", "ieeg", "fnirs"):
        adapted = inject_lora(get_encoder(modality, "GPU"), config_of("default"))
        counts = count_trainable_params(adapted)
        assert counts["trainable"] == counts["lora_params"] == 49_152
        assert counts["trainable"] / published < 0.01
        share = counts["trainable"] / counts["base_params_frozen"]
        record_property(f"share_{modality}", round(share, 5))
        assert 0.026 < share < 0.031


def test_lora_after_manual_update_changes_output(frozen, adapted, inputs, record_property):
    before = run(frozen, inputs)
    perturb(adapted)
    difference = max_abs_diff(run(adapted, inputs), before)
    record_property("max_abs_diff", difference)
    assert difference > 1e-5
    np.testing.assert_array_equal(run(frozen, inputs), before)


def test_gradients_reach_every_lora_matrix(adapted, inputs):
    perturb(adapted)
    variables = [variable.value for variable in adapted.model.trainable_variables]
    assert len(variables) == 2 * len(ATTENTION)
    with tf.device("GPU"), tf.GradientTape() as tape:
        loss = tf.reduce_mean(adapted(inputs) ** 2)
    for variable, gradient in zip(variables, tape.gradient(loss, variables), strict=True):
        assert np.isfinite(gradient).all() and np.any(gradient), variable.name


def test_lora_save_load_preserves_output(frozen, adapted, inputs, record_property):
    perturb(adapted)
    adapter = LoRAAdapter.from_encoder("test_lora", adapted, notes="written by the tests")
    # In the repository's gitignored folder, as real adapters will be.
    registry = AdapterRegistry(data_tools.ROOT / "outputs/adapters")
    folder = registry.add(adapter, overwrite=True)
    assert {path.name for path in folder.iterdir()} == {"adapter.json", "weights.npz"}
    assert "test_lora" in registry.list()
    for path in folder.iterdir():
        record_property(path.name, path.stat().st_size)

    loaded = registry.get("test_lora")
    assert loaded.total_params() == 49_152
    assert loaded.encoder_sha in (REFS / "weights.meta.txt").read_text()
    assert loaded.encoder_repo_sha == (REFS / "universal-brain.pin").read_text().strip()
    fresh = apply_adapter(frozen, loaded)
    assert fresh is not adapted
    np.testing.assert_array_equal(run(fresh, inputs), run(adapted, inputs))


def test_attention_maps_still_work(frozen, adapted, inputs):
    with tf.device("GPU"):
        expected = {name: maps.numpy() for name, maps in frozen.get_attention_maps(inputs).items()}
        at_init = {name: maps.numpy() for name, maps in adapted.get_attention_maps(inputs).items()}
        perturb(adapted)
        updated = adapted.get_attention_maps(inputs)
        assert len(expected) == 6
        assert at_init.keys() == expected.keys() == updated.keys()
        for name, maps in expected.items():
            np.testing.assert_array_equal(at_init[name], maps)
            assert updated[name].shape == maps.shape
            assert max_abs_diff(updated[name], maps) > 1e-7
        layers = adapted.get_layer_activations(inputs, adapted.layer_names)
        assert len(layers) == len(frozen.layer_names)
