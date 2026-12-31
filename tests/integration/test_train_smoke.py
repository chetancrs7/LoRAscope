"""``make train-smoke`` on the released weights and real EEG, on the GPU."""

import dataclasses

import numpy as np
import pytest
import tensorflow as tf
import yaml
from mlflow import MlflowClient

from lorascope.lora import LoRAAdapter, apply_adapter
from lorascope.training import mlflow_flavour, tracking
from lorascope.training.callbacks import Callback
from lorascope.training.train import run_training
from tests import data_tools
from tests.parity_tools import REFS
from tests.training_tools import CONDITION, history, require_everything, smoke_config

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


class Capture(Callback):
    """Keeps the trainer, whose adapter is still in memory."""

    def on_train_end(self, logs):
        self.result = self.trainer


@dataclasses.dataclass
class Finished:
    config: object
    result: object
    trainer: object
    client: MlflowClient
    run: object


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    require_everything()
    folder = tmp_path_factory.mktemp("smoke")
    config = smoke_config(folder, aux_head={"lr": 1e-3}, probe_slots=["attention"])
    capture = Capture()
    result = run_training(config, [capture])
    client = MlflowClient()
    return Finished(config, result, capture.result, client, client.get_run(result.run_id))


def test_the_run_is_complete(smoke):
    config, run = smoke.config, smoke.run
    assert run.info.status == "FINISHED"
    assert run.info.run_name == config.tracking.run_name
    experiment = smoke.client.get_experiment(run.info.experiment_id)
    assert experiment.name == smoke.result.experiment_name == "lorascope/smoke"

    params = run.data.params
    assert params["lora.rank"] == "8" and params["data.dataset_id"] == "ds002778"
    assert params["objective.mask_ratio"] == "0.35" and params["max_steps"] == "20"
    assert len(params) == len(tracking.flatten(config.model_dump(mode="json")))

    tags = run.data.tags
    assert tags["config_hash"] == smoke.result.config_hash == config.config_hash()
    assert tags["encoder_sha"] in (REFS / "weights.meta.txt").read_text()
    assert tags["dataset_id"] == "ds002778"
    assert len(tags["git_commit"]) == 40 and tags["git_dirty"] in ("true", "false")
    assert tags["adapter_name"] == config.tracking.run_name
    assert int(tags["adapter_params"]) == 52_224
    assert int(tags["adapter_bytes"]) == 4 * 52_224


def test_metrics_are_logged_once_per_step(smoke, record_property):
    metrics = history(smoke.config, smoke.result.run_id)
    steps = {name: [step for step, _ in values] for name, values in metrics.items()}
    for name in ("train_loss", "lr", "grad_norm"):
        assert steps[name] == list(range(1, 21))
    for name in ("val_loss", "aux_head_accuracy", "aux_head_auc"):
        assert steps[name] == [0, 10, 20]
    final = dict(metrics["final_val_loss"])[0]
    assert final == dict(metrics["val_loss"])[20] == smoke.result.metrics["val_loss"]
    assert final < dict(metrics["val_loss"])[0]  # better than without an adapter
    record_property("val_loss", [value for _, value in metrics["val_loss"]])
    record_property("train_loss", [round(value, 4) for _, value in metrics["train_loss"]])


def test_artifacts_are_small_and_hold_no_data(smoke):
    paths = {entry.path for entry in smoke.client.list_artifacts(smoke.result.run_id)}
    assert paths == {"adapter", "config.yaml"}
    files = smoke.client.list_artifacts(smoke.result.run_id, "adapter")
    names = {entry.path.removeprefix("adapter/") for entry in files}
    assert names == {"MLmodel", "adapter.json", "weights.npz", "flavour_config.json"}
    assert sum(entry.file_size for entry in files) < 300_000
    text = smoke.client.download_artifacts(smoke.result.run_id, "config.yaml")
    with open(text, encoding="utf-8") as file:
        assert yaml.safe_load(file)["condition"] == CONDITION


def test_the_logged_adapter_works_like_the_trained_one(smoke):
    path = smoke.client.download_artifacts(smoke.result.run_id, "adapter")
    logged = LoRAAdapter.load(path)
    assert logged.training_metadata["run_id"] == smoke.result.run_id
    assert logged.training_metadata["config_hash"] == smoke.result.config_hash
    assert logged.training_metadata["final_step"] == 20
    inputs = data_tools.batch(CONDITION, "val", 2)
    with tf.device("GPU"):
        expected = smoke.trainer.adapted(inputs).numpy()
        frozen = smoke.trainer.encoder(inputs).numpy()
        actual = apply_adapter(smoke.trainer.encoder, logged)(inputs).numpy()
    np.testing.assert_array_equal(actual, expected)
    assert np.abs(expected - frozen).max() > 1e-3


def test_the_adapter_is_registered_under_its_alias(smoke):
    assert smoke.result.registered_version == "lorascope-smoke version 1"
    assert smoke.result.aliases == ("newest",)
    version = smoke.client.get_model_version_by_alias("lorascope-smoke", "newest")
    assert version.run_id == smoke.result.run_id
    adapter = mlflow_flavour.load_model("models:/lorascope-smoke@newest")
    assert adapter.name == smoke.config.tracking.run_name


def test_the_probe_slot_saw_every_evaluation(smoke):
    queue = smoke.trainer.checkpoint_dir / "probes/attention.jsonl"
    assert len(queue.read_text().splitlines()) == 3
