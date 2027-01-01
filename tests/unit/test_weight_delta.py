"""The structure of weight changes, on small random encoders."""

import numpy as np
import pytest

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, LoRAConfig, inject_lora, lora_layers
from lorascope.probes.weight_delta import delta_per_module, delta_similarity_across_adapters
from tests.small_encoder import DEPTH, write_checkpoint, write_refs

pytestmark = pytest.mark.unit

RANK = 3
SETTINGS = LoRAConfig(
    rank=RANK, alpha=6, dropout=0, target_modules=("wq", "wk", "wv", "wo", "patch_projection")
)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("encoder")
    write_refs(folder)
    return folder


def adapted_encoder(folder, seed, modality="eeg", settings=SETTINGS):
    path = folder / f"{modality}.npz"
    if not path.exists():
        write_checkpoint(path, modality)
    encoder = inject_lora(Encoder(path, modality), settings)
    rng = np.random.default_rng(seed)
    for layer in lora_layers(encoder).values():
        layer.A.assign(rng.normal(size=layer.A.shape))
        layer.B.assign(rng.normal(size=layer.B.shape))
    return encoder


def test_every_module_is_described(folder):
    encoder = adapted_encoder(folder, 0)
    result = delta_per_module(encoder)
    layers = lora_layers(encoder)
    assert list(result["modules"]) == list(layers) and len(layers) == 4 * DEPTH + 1
    for path, values in result["modules"].items():
        layer = layers[path]
        delta = layer.A.numpy().astype(float) @ layer.B.numpy().astype(float) * 2
        assert values["frobenius_norm"] == pytest.approx(np.linalg.norm(delta), rel=1e-5)
        assert values["frobenius_norm"] > 0
        assert values["rank"] == RANK and values["scaling"] == 2
        spectrum = values["svd_spectrum"]
        assert spectrum.shape == (RANK,)
        expected = np.linalg.svd(delta, compute_uv=False)
        np.testing.assert_allclose(spectrum, expected[:RANK], rtol=1e-4)
        assert expected[RANK] < 1e-10  # nothing is left out
        assert np.linalg.norm(spectrum) == pytest.approx(values["frobenius_norm"], rel=1e-5)


def test_importance_of_blocks(folder):
    encoder = adapted_encoder(folder, 0)
    total, mean = (delta_per_module(encoder, how) for how in ("sum", "mean"))
    norms = {path: values["frobenius_norm"] for path, values in total["modules"].items()}
    assert list(total["block_importance"]) == ["input", "block_0", "block_1"]
    expected = sum(norms[f"block_1/attention/{name}"] for name in ("wq", "wk", "wv", "wo"))
    assert total["block_importance"]["block_1"] == pytest.approx(expected)
    assert mean["block_importance"]["block_1"] == pytest.approx(expected / 4)
    assert total["block_importance"]["input"] == norms["input/patch_projection"]


def test_a_new_adapter_has_no_delta(folder):
    path = folder / "eeg.npz"
    if not path.exists():
        write_checkpoint(path, "eeg")
    frozen = Encoder(path, "eeg")
    result = delta_per_module(inject_lora(frozen, SETTINGS))
    assert set(result["block_importance"].values()) == {0.0}
    with pytest.raises(ValueError, match="no LoRA layers"):
        delta_per_module(frozen)


def test_similarity_across_adapters(folder):
    encoder = adapted_encoder(folder, 0)
    first = LoRAAdapter.from_encoder("first", encoder, refs=folder)
    for layer in lora_layers(encoder).values():
        layer.B.assign(-2 * layer.B)
    opposite = LoRAAdapter.from_encoder("opposite", encoder, refs=folder)
    other = LoRAAdapter.from_encoder("other", adapted_encoder(folder, 1), refs=folder)
    result = delta_similarity_across_adapters([first, opposite, other])
    assert result["adapters"] == ["first", "opposite", "other"]
    assert result["modules"].keys() == result["summary"].keys() == lora_layers(encoder).keys()
    for matrix in (result["matrix"], *result["modules"].values()):
        assert matrix.shape == (3, 3)
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(matrix), 1, atol=1e-12)
        assert matrix[0, 1] == pytest.approx(-1, abs=1e-6)
        assert abs(matrix[0, 2]) < 0.6

    a, b = (np.concatenate([d.ravel() for d in x.deltas().values()]) for x in (first, other))
    expected = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    assert result["matrix"][0, 2] == pytest.approx(expected, abs=1e-12)
    path = "block_0/attention/wq"
    matrix = result["modules"][path]
    assert result["summary"][path] == pytest.approx(
        (matrix[0, 1] + matrix[0, 2] + matrix[1, 2]) / 3
    )


def test_only_modules_of_the_same_shape_are_compared(folder):
    eeg = LoRAAdapter.from_encoder("eeg", adapted_encoder(folder, 0), refs=folder)
    fnirs = LoRAAdapter.from_encoder("fnirs", adapted_encoder(folder, 1, "fnirs"), refs=folder)
    result = delta_similarity_across_adapters([eeg, fnirs])
    assert len(result["modules"]) == 4 * DEPTH  # not the patch projection
    few = SETTINGS.model_copy(update={"target_modules": ("patch_projection",)})
    only_input = adapted_encoder(folder, 1, "fnirs", few)
    adapter = LoRAAdapter.from_encoder("input", only_input, refs=folder)
    with pytest.raises(ValueError, match="no module in common"):
        delta_similarity_across_adapters([eeg, adapter])
    with pytest.raises(ValueError, match="same encoder weights"):
        delta_similarity_across_adapters([eeg, fnirs.model_copy(update={"encoder_sha": "b" * 64})])


def test_a_change_of_zero_has_no_direction(folder):
    encoder = adapted_encoder(folder, 0)
    some = LoRAAdapter.from_encoder("some", encoder, refs=folder)
    for layer in lora_layers(encoder).values():
        layer.B.assign(0 * layer.B)
    none = LoRAAdapter.from_encoder("none", encoder, refs=folder)
    matrix = delta_similarity_across_adapters([some, none])["matrix"]
    assert matrix[0, 0] == pytest.approx(1) and np.isnan(matrix[0, 1])
