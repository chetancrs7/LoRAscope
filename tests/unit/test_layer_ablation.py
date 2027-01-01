"""Switching off the adapter in single blocks, on a small random encoder."""

import numpy as np
import pytest

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, lora_layers
from lorascope.probes.cka import linear_cka
from lorascope.probes.config import LinearProbeConfig
from lorascope.probes.layer_ablation import (
    INPUT,
    ablate_adapter_at_layer,
    ablated,
    ablation_effect,
    adapted_blocks,
)
from tests.small_encoder import DIM, write_refs
from tests.training_tools import small_dataset
from tests.unit.test_weight_delta import adapted_encoder

pytestmark = pytest.mark.unit

LAYERS = ["block_0/attention", "block_1/attention", "output"]


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """A frozen encoder, its adapted version, the adapter, and 24 labelled windows."""
    folder = tmp_path_factory.mktemp("ablation")
    write_refs(folder)
    adapted = adapted_encoder(folder, 0)
    for layer in lora_layers(adapted).values():
        layer.B.assign(0.3 * layer.B)
    adapter = LoRAAdapter.from_encoder("a", adapted, refs=folder)
    rows = next(iter(small_dataset("eeg", 24, 0).batch(24).as_numpy_iterator()))
    inputs = {name: rows[name] for name in ("x", "channel_positions")}
    return Encoder(folder / "eeg.npz", "eeg"), adapted, adapter, inputs, rows["label"]


def weights(encoder):
    return [m.numpy() for layer in lora_layers(encoder).values() for m in (layer.A, layer.B)]


def test_blocks_are_switched_off_and_on_again(case):
    frozen, adapted, adapter, inputs, _ = case
    assert adapted_blocks(adapted) == [INPUT, 0, 1]
    before = weights(adapted)
    base = frozen.get_layer_activations(inputs, frozen.layer_names)
    full = adapted.get_layer_activations(inputs, adapted.layer_names)
    without_0 = ablate_adapter_at_layer(adapted, None, [0], inputs)
    nothing_left = ablate_adapter_at_layer(adapted, None, [INPUT, 0, 1], inputs)
    assert list(without_0) == list(adapted.layer_names)
    for name in adapted.layer_names:
        np.testing.assert_array_equal(nothing_left[name], base[name])
        # Block 0 changes nothing that comes before it.
        earlier = name in ("input_projection", "embeddings")
        assert np.array_equal(without_0[name], full[name]) == earlier, name
    for now, then in zip(weights(adapted), before, strict=True):
        np.testing.assert_array_equal(now, then)

    # The same from the frozen encoder and a saved adapter, which leaves the encoder as it is
    from_adapter = ablate_adapter_at_layer(frozen, adapter, [0], inputs, ["output"])
    assert list(from_adapter) == ["output"] and not lora_layers(frozen)
    np.testing.assert_array_equal(from_adapter["output"], without_0["output"])


def test_weights_come_back_after_an_error(case):
    _, adapted, *_ = case
    before = weights(adapted)
    with pytest.raises(ZeroDivisionError), ablated(adapted, [1]):
        layer = lora_layers(adapted)["block_1/attention/wq"]
        assert not layer.B.numpy().any() and layer.A.numpy().any()
        raise ZeroDivisionError
    for now, then in zip(weights(adapted), before, strict=True):
        np.testing.assert_array_equal(now, then)


def test_effect_of_each_block(case):
    frozen, adapted, adapter, inputs, _ = case
    base = frozen.get_layer_activations(inputs, LAYERS)
    result = ablation_effect(frozen, adapter, base, inputs, [INPUT, 0, 1], LAYERS)
    effects = result["per_ablated_layer"]
    assert list(effects) == [INPUT, 0, 1]
    for index, effect in effects.items():
        by_layer = effect["cka_delta_by_layer"]
        assert list(by_layer) == LAYERS
        assert effect["cka_delta"] == pytest.approx(np.mean(list(by_layer.values())))
        assert effect["probe_delta"] is None
        ablation = ablate_adapter_at_layer(adapted, None, [index], inputs, LAYERS)
        full = adapted.get_layer_activations(inputs, LAYERS)
        for name in LAYERS:
            b, a, f = (np.reshape(x[name], (-1, DIM)) for x in (base, ablation, full))
            expected = float(linear_cka(b, a)) - float(linear_cka(b, f))
            assert by_layer[name] == pytest.approx(expected, abs=1e-5)
    assert effects[1]["cka_delta_by_layer"]["block_0/attention"] == 0
    assert effects[1]["cka_delta_by_layer"]["output"] != 0


def test_a_block_that_does_everything_explains_everything(case):
    """If only block 1 has an effect, only switching it off brings the frozen encoder back."""
    frozen, adapted, _, inputs, _ = case
    base = frozen.get_layer_activations(inputs, ["output"])
    with ablated(adapted, [INPUT, 0]):
        result = ablation_effect(adapted, None, base, inputs, [0, 1], ["output"])
    change = 1 - result["cka"]["output"]
    assert change > 1e-3
    assert result["per_ablated_layer"][0]["cka_delta"] == 0
    assert result["per_ablated_layer"][1]["cka_delta"] == pytest.approx(change, abs=1e-5)


def test_effect_on_the_linear_probe(case):
    frozen, adapted, _, inputs, labels = case
    few = {name: values[:4] for name, values in inputs.items()}
    base = frozen.get_layer_activations(few, LAYERS)
    settings = LinearProbeConfig(C=0.1)
    arguments = (adapted, None, base, few, [0], LAYERS)
    result = ablation_effect(
        *arguments, labels=labels, labelled_inputs=inputs, linear_probe=settings
    )
    assert 0 <= result["accuracy"] <= 1
    assert -1 <= result["per_ablated_layer"][0]["probe_delta"] <= 1
    # Four windows are too few for cross-validation.
    assert (
        ablation_effect(*arguments, labels=labels[:4])["per_ablated_layer"][0]["probe_delta"]
        is None
    )


def test_unsuitable_arguments(case):
    frozen, adapted, adapter, inputs, _ = case
    with pytest.raises(ValueError, match="no LoRA layers in"):
        ablate_adapter_at_layer(adapted, None, [2], inputs)
    with pytest.raises(ValueError, match="an adapter is needed"):
        ablate_adapter_at_layer(frozen, None, [0], inputs)
    with pytest.raises(ValueError, match="pass the frozen encoder"):
        ablate_adapter_at_layer(adapted, adapter, [0], inputs)
