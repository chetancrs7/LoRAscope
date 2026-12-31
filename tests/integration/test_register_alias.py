"""Adapters in the MLflow registry: versions, aliases, and the custom flavour.

These tests need neither the released weights nor a GPU.
"""

import json
import subprocess
import sys

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, apply_adapter, inject_lora, lora_layers
from lorascope.training import mlflow_flavour, tracking
from tests.small_encoder import make_inputs, write_checkpoint, write_refs
from tests.training_tools import smoke_config, subprocess_environment

pytestmark = pytest.mark.integration

NAME = "lorascope-smoke"


@pytest.fixture(scope="module")
def encoder(tmp_path_factory):
    return Encoder(write_checkpoint(tmp_path_factory.mktemp("weights") / "w.npz", "eeg"), "eeg")


@pytest.fixture(scope="module")
def adapters(encoder, tmp_path_factory):
    """Two adapters with random weights, and the encoders that they came from."""
    refs = tmp_path_factory.mktemp("refs")
    write_refs(refs)
    config = smoke_config(refs)
    made = []
    for seed in (0, 1):
        adapted = inject_lora(encoder, config.lora)
        rng = np.random.default_rng(seed)
        for layer in lora_layers(adapted).values():
            layer.B.assign(rng.normal(0, 0.1, layer.B.shape))
        made.append((LoRAAdapter.from_encoder(f"adapter-{seed}", adapted, refs=refs), adapted))
    return made


def assert_same(actual, expected):
    assert actual.model_dump() == expected.model_dump()
    assert actual.weights.keys() == expected.weights.keys()
    for path, entry in expected.weights.items():
        for key, value in entry.items():
            np.testing.assert_array_equal(actual.weights[path][key], value)


def record(config, adapter, folder):
    with tracking.start_run(config, adapter.encoder_sha):
        tracking.log_adapter(adapter, folder)
        return tracking.register_adapter(adapter.name, config)


def test_flavour_round_trip(adapters, encoder, tmp_path):
    adapter, adapted = adapters[0]
    mlflow_flavour.save_model(adapter, tmp_path / "model")
    assert {path.name for path in (tmp_path / "model").iterdir()} == {
        "MLmodel",
        "adapter.json",
        "weights.npz",
        "flavour_config.json",
    }
    loaded = mlflow_flavour.load_model(tmp_path / "model")
    assert_same(loaded, adapter)
    inputs = make_inputs("eeg")
    np.testing.assert_array_equal(apply_adapter(encoder, loaded)(inputs), adapted(inputs))

    # Through MLflow's own interface, as serving tools do.
    model = mlflow.pyfunc.load_model(str(tmp_path / "model"))
    assert_same(model.get_raw_model(), adapter)
    with pytest.raises(NotImplementedError, match="apply_adapter"):
        model.predict([[0.0]])


def test_folders_that_do_not_fit_are_rejected(adapters, tmp_path):
    mlflow_flavour.save_model(adapters[0][0], tmp_path)
    settings = json.loads((tmp_path / "flavour_config.json").read_text())
    (tmp_path / "flavour_config.json").write_text(
        json.dumps({**settings, "encoder_modality": "meg"})
    )
    with pytest.raises(ValueError, match="another encoder"):
        mlflow_flavour.load_model(tmp_path)
    (tmp_path / "MLmodel").write_text("flavors:\n  python_function: {}\n")
    with pytest.raises(ValueError, match="not a LoRAscope adapter"):
        mlflow_flavour.load_model(tmp_path)


@pytest.mark.parametrize("store", ["file:{}/mlruns-test", "sqlite:///{}/mlflow.db"])
def test_aliases_follow_the_newest_adapter(store, adapters, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # SQLite stores keep artifacts in the working directory
    uri = store.format(tmp_path)
    settings = {"tracking.tracking_uri": uri}
    first = smoke_config(tmp_path, **settings, **{"tracking.extra_aliases": ["baseline"]})
    second = smoke_config(tmp_path, **settings)
    assert record(first, adapters[0][0], tmp_path / "a") == "1"
    client = MlflowClient()
    assert_same(mlflow_flavour.load_model(f"models:/{NAME}@newest"), adapters[0][0])

    assert record(second, adapters[1][0], tmp_path / "b") == "2"
    versions = {
        alias: str(client.get_model_version_by_alias(NAME, alias).version)
        for alias in ("newest", "baseline")
    }
    assert versions == {"newest": "2", "baseline": "1"}
    assert_same(mlflow_flavour.load_model(f"models:/{NAME}@newest"), adapters[1][0])
    assert_same(mlflow_flavour.load_model(f"models:/{NAME}@baseline"), adapters[0][0])
    assert_same(mlflow_flavour.load_model(f"models:/{NAME}/1"), adapters[0][0])


def test_registration_can_be_switched_off(adapters, tmp_path):
    config = smoke_config(tmp_path, **{"tracking.register_model": False})
    assert record(config, adapters[0][0], tmp_path / "a") is None
    with pytest.raises(MlflowException):
        MlflowClient().get_registered_model(NAME)


def test_a_failed_run_is_closed_and_marked(adapters, tmp_path):
    config = smoke_config(tmp_path)
    with pytest.raises(ZeroDivisionError), tracking.start_run(config, "a" * 64) as run:
        raise ZeroDivisionError
    assert mlflow.active_run() is None
    assert MlflowClient().get_run(run.info.run_id).info.status == "FAILED"


def test_loading_needs_no_training_code(adapters, tmp_path):
    mlflow_flavour.save_model(adapters[0][0], tmp_path / "model")
    program = f"""
import sys
from lorascope.training.mlflow_flavour import load_model
print(load_model({str(tmp_path / "model")!r}).name)
unwanted = ("hydra", "mne", "lorascope.training.trainer", "lorascope.training.config")
print([name for name in unwanted if name in sys.modules])
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=True,
        env=subprocess_environment(),
    )
    assert result.stdout.split("\n")[:2] == ["adapter-0", "[]"]
