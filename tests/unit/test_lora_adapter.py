"""Saved adapters, the registry, and the files in ``configs/lora``."""

import gc
import json
import weakref

import numpy as np
import pytest
from pydantic import ValidationError

from lorascope.encoder import Encoder
from lorascope.lora import (
    AdapterRegistry,
    LoRAAdapter,
    LoRAConfig,
    apply_adapter,
    inject_lora,
    list_targets,
    load_lora_config,
    lora_layers,
    share_frozen_weights,
)
from tests.data_tools import CONFIGS, ROOT
from tests.small_encoder import INPUTS, make_inputs, write_checkpoint, write_refs

pytestmark = pytest.mark.unit

LORA_CONFIGS = {path.stem: path for path in sorted((ROOT / "configs/lora").glob("*.yaml"))}
CONFIG = LoRAConfig(rank=4, target_modules=["wq", "wk", "wv", "wo", "patch_projection"])


@pytest.fixture(scope="module")
def refs(tmp_path_factory):
    """The two files of Phase 1, for the small encoders."""
    folder = tmp_path_factory.mktemp("refs")
    write_refs(folder)
    return folder


@pytest.fixture(scope="module")
def encoders(tmp_path_factory):
    folder = tmp_path_factory.mktemp("weights")
    return {
        modality: Encoder(write_checkpoint(folder / f"{modality}.npz", modality), modality)
        for modality in INPUTS
    }


@pytest.fixture(scope="module")
def make_adapter(encoders, refs):
    def make(name, seed, modality="eeg", config=CONFIG, **values):
        rng = np.random.default_rng(seed)
        adapted = inject_lora(encoders[modality], config)
        for layer in lora_layers(adapted).values():
            layer.B.assign(rng.normal(0, 0.1, layer.B.shape))
        return adapted, LoRAAdapter.from_encoder(name, adapted, refs=refs, **values)

    return make


@pytest.mark.parametrize("modality", list(INPUTS))
def test_a_saved_adapter_gives_the_same_output(modality, encoders, make_adapter, tmp_path):
    metadata = {"dataset": "ds1", "epochs": 3, "losses": [0.5, 0.25], "best": None}
    adapted, adapter = make_adapter("a", 0, modality, training_metadata=metadata, notes="µV")
    registry = AdapterRegistry(tmp_path / "adapters")
    folder = registry.add(adapter)
    assert sorted(path.name for path in folder.iterdir()) == ["adapter.json", "weights.npz"]

    loaded = registry.get("a")
    assert loaded.model_dump() == adapter.model_dump()
    assert loaded.training_metadata == metadata
    assert loaded.weights.keys() == adapter.weights.keys()
    for path, entry in adapter.weights.items():
        assert loaded.weights[path].keys() == {"A", "B", "rank", "alpha", "scaling"}
        for key, value in entry.items():
            np.testing.assert_array_equal(loaded.weights[path][key], value)

    inputs = make_inputs(modality)
    before = encoders[modality](inputs).numpy()
    restored = apply_adapter(encoders[modality], loaded)
    np.testing.assert_array_equal(restored(inputs), adapted(inputs))
    assert np.abs(restored(inputs) - before).max() > 1e-6
    np.testing.assert_array_equal(encoders[modality](inputs), before)


def test_the_files_describe_themselves(make_adapter, tmp_path):
    _, adapter = make_adapter("a", 0)
    adapter.save(tmp_path)
    values = json.loads((tmp_path / "adapter.json").read_text(encoding="utf-8"))
    assert values["encoder_sha"] == "a" * 64
    assert values["encoder_repo_sha"] == values["encoder_revision"] == "0" * 40
    assert values["created_at"].endswith("Z")
    with np.load(tmp_path / "weights.npz") as file:
        shapes = {name: list(file[name].shape) for name in file.files}
    assert shapes == {
        f"{path}/{key}": shape
        for path, entry in values["modules"].items()
        for key, shape in entry.items()
    }
    count = sum(np.prod(shape) for shape in shapes.values())
    assert adapter.total_params() == count
    assert adapter.byte_size() == 4 * count


def test_switching_adapters_reuses_the_layers(encoders, make_adapter):
    first, adapter = make_adapter("a", 0)
    second, _ = make_adapter("b", 1)
    inputs = make_inputs("eeg")
    assert np.abs(first(inputs) - second(inputs)).max() > 1e-6
    assert apply_adapter(second, adapter) is second
    np.testing.assert_array_equal(second(inputs), first(inputs))


@pytest.mark.parametrize("modality", list(INPUTS))
def test_frozen_weights_can_be_shared(modality, encoders, make_adapter):
    """The output stays the same to the last bit, and the copies are gone."""
    encoder = encoders[modality]
    before = [variable.numpy() for variable in encoder.model.weights]
    _, adapter = make_adapter("a", 0, modality)
    separate, shared = apply_adapter(encoder, adapter), apply_adapter(encoder, adapter)
    copies = [weakref.ref(v._value) for v in shared.model.weights]
    share_frozen_weights(shared, encoder)
    gc.collect()
    assert sum(copy() is not None for copy in copies) == 2 * len(adapter.weights)

    inputs = make_inputs(modality)
    np.testing.assert_array_equal(shared(inputs), separate(inputs))
    assert np.abs(shared(inputs) - encoder(inputs)).max() > 1e-3
    own = {id(v._value) for v in shared.model.weights}
    assert {id(v._value) for v in encoder.model.weights} < own
    for variable, value in zip(encoder.model.weights, before, strict=True):
        np.testing.assert_array_equal(variable, value)


def test_only_the_encoder_it_was_made_from_can_share(encoders, make_adapter):
    other = encoders["eeg"].copy()
    other.model.weights[0].assign(other.model.weights[0] + 1)
    for encoder in (other, encoders["fnirs"]):
        with pytest.raises(ValueError, match="not made from this encoder"):
            share_frozen_weights(make_adapter("a", 0)[0], encoder)


def test_unfit_adapters_are_rejected(encoders, make_adapter, refs):
    _, adapter = make_adapter("a", 0)
    with pytest.raises(ValueError, match="was made for"):
        apply_adapter(encoders["fnirs"], adapter)
    other = adapter.model_copy(update={"encoder_revision": "1" * 40})
    with pytest.raises(ValueError, match="was made for"):
        apply_adapter(encoders["eeg"], other)
    for change in ({"rank": 2}, {"alpha": 8.0}, {"target_modules": ["wq"]}):
        injected = inject_lora(encoders["eeg"], CONFIG.model_copy(update=change))
        before = [layer.B.numpy() for layer in lora_layers(injected).values()]
        with pytest.raises(ValueError, match="do not fit"):
            apply_adapter(injected, adapter)
        for value, layer in zip(before, lora_layers(injected).values(), strict=True):
            np.testing.assert_array_equal(layer.B, value)
    with pytest.raises(ValueError, match="no LoRA layers"):
        LoRAAdapter.from_encoder("a", encoders["eeg"], refs=refs)


def test_the_recorded_weights_must_be_the_encoders(encoders, tmp_path):
    adapted = inject_lora(encoders["eeg"], CONFIG)
    (tmp_path / "weights.meta.txt").write_text(
        f"model.safetensors sha256: {'a' * 64}\nhf_revision: {'1' * 40}\n"
    )
    (tmp_path / "universal-brain.pin").write_text("0" * 40)
    with pytest.raises(ValueError, match="describes the revisions"):
        LoRAAdapter.from_encoder("a", adapted, refs=tmp_path)


def test_damaged_adapters_are_rejected(make_adapter, tmp_path):
    _, adapter = make_adapter("a", 0)
    weights = {path: dict(entry) for path, entry in adapter.weights.items()}
    entry = weights["block_0/attention/wq"]
    for key, value, message in [
        ("A", np.full_like(entry["A"], np.nan), "not finite"),
        ("A", entry["A"].astype(np.float64), "float32"),
        ("A", entry["A"][:, 1:], "rank"),
        ("scaling", 1.0, "scaling"),
    ]:
        changed = {**weights, "block_0/attention/wq": {**entry, key: value}}
        with pytest.raises(ValidationError, match=message):
            LoRAAdapter(**{**dict(adapter), "weights": changed})
    adapter.save(tmp_path)
    with np.load(tmp_path / "weights.npz") as file:
        arrays = {name: file[name] for name in file.files}
    del arrays["block_0/attention/wq/B"]
    np.savez_compressed(tmp_path / "weights.npz", **arrays)
    with pytest.raises(ValueError, match="does not hold what"):
        LoRAAdapter.load(tmp_path)


@pytest.mark.parametrize("name", ["", "../a", "a/b", ".hidden", "a b"])
def test_names_must_be_safe_folder_names(name, make_adapter):
    with pytest.raises(ValidationError):
        make_adapter(name, 0)


def test_registry_lists_and_protects_adapters(make_adapter, tmp_path):
    registry = AdapterRegistry(tmp_path / "adapters")
    assert registry.list() == []
    _, first = make_adapter("b", 0)
    _, second = make_adapter("b", 1)
    registry.add(first)
    registry.add(make_adapter("a", 0)[1])
    (registry.root / "not-an-adapter").mkdir()
    assert registry.list() == ["a", "b"]
    with pytest.raises(FileExistsError, match="already is an adapter"):
        registry.add(second)
    path = "block_0/attention/wq"
    np.testing.assert_array_equal(registry.get("b").weights[path]["B"], first.weights[path]["B"])
    registry.add(second, overwrite=True)
    np.testing.assert_array_equal(registry.get("b").weights[path]["B"], second.weights[path]["B"])
    with pytest.raises(KeyError, match="no adapter 'c'"):
        registry.get("c")


def test_compare_measures_the_weight_changes(make_adapter, tmp_path):
    registry = AdapterRegistry(tmp_path)
    _, first = make_adapter("first", 0)
    weights = first.weights

    def variant(name, change, **values):
        changed = {path: {**entry, **change(entry)} for path, entry in weights.items()}
        return LoRAAdapter(**{**dict(first), "name": name, "weights": changed, **values})

    registry.add(first)
    # Other matrices with the same product: rotate the space between A and B.
    rotation, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(4, 4)))
    rotation = rotation.astype(np.float32)
    registry.add(
        variant("same", lambda e: {"A": e["A"] @ rotation, "B": rotation.T @ e["B"]}),
    )
    registry.add(variant("opposite", lambda e: {"B": -2 * e["B"]}))
    registry.add(variant("zero", lambda e: {"B": 0 * e["B"]}))
    registry.add(variant("foreign", lambda e: {}, encoder_sha="b" * 64))

    deltas = first.deltas()
    norm = np.sqrt(sum(np.sum(delta**2) for delta in deltas.values()))
    same = registry.compare("first", "same")
    assert same["modules"].keys() == weights.keys()
    assert same["overall"]["norm_a"] == pytest.approx(norm)
    assert same["overall"]["norm_difference"] < 1e-5 * norm
    assert same["overall"]["cosine_similarity"] == pytest.approx(1)
    opposite = registry.compare("first", "opposite")
    for path, result in opposite["modules"].items():
        size = np.linalg.norm(deltas[path])
        assert result["norm_b"] == pytest.approx(2 * size)
        assert result["norm_difference"] == pytest.approx(3 * size)
        assert result["cosine_similarity"] == pytest.approx(-1)
    assert registry.compare("first", "zero")["overall"]["cosine_similarity"] is None
    with pytest.raises(ValueError, match="different encoder weights"):
        registry.compare("first", "foreign")
    json.dumps([same, opposite])  # Phase 6 logs these

    # Another modality has a patch projection of another shape.
    registry.add(make_adapter("fnirs", 0, "fnirs")[1])
    across = registry.compare("first", "fnirs")
    assert across["different_shapes"] == ["input/patch_projection"]
    assert len(across["modules"]) == len(weights) - 1
    registry.add(make_adapter("part", 0, config=LoRAConfig(target_modules=["wq"]))[1])
    part = registry.compare("first", "part")
    assert all(path.endswith("/wq") for path in part["modules"])
    assert len(part["only_in_a"]) == len(weights) - len(part["modules"])
    assert part["only_in_b"] == []


def test_every_condition_has_a_lora_config():
    assert set(LORA_CONFIGS) == {"default", *CONFIGS}


@pytest.mark.parametrize("name", LORA_CONFIGS)
def test_lora_config_files(name, encoders):
    config = load_lora_config(LORA_CONFIGS[name])
    is_default = name == "default"
    assert (config.rank, config.alpha, config.scaling()) == (8, 16.0, 2.0)
    assert config.dropout == (0.0 if is_default else 0.1)
    assert (config.init_a, config.init_b, config.use_rslora) == ("kaiming_uniform", "zeros", False)
    matches = [target["matches_target"] for target in list_targets(encoders["eeg"], config)]
    assert matches == [not is_default, *[True] * (len(matches) - 1)]
