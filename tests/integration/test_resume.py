"""An interrupted training run continues in the same MLflow run, without a trace."""

import pytest
from mlflow import MlflowClient

from lorascope.training.train import run_training
from lorascope.training.trainer import read_marker
from tests.training_tools import Recorder, history, require_everything, smoke_config

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


def test_resume_continues_the_run(tmp_path, record_property):
    require_everything()
    probes = {"probes.every_n_steps": 6}
    whole = run_training(smoke_config(tmp_path, "whole", **probes))

    # Stopped at step 13. The last checkpoint is of step 10, but 11 to 13 are logged already,
    # and so are the probes of step 12.
    config = smoke_config(tmp_path, "resumed", **probes)
    with pytest.raises(KeyboardInterrupt):
        run_training(config, [Recorder(stop_at=13)])
    marker = read_marker(config.checkpoint_dir)
    assert marker["step"] == 10
    client, run_id = MlflowClient(), marker["run_id"]
    assert client.get_run(run_id).info.status == "FAILED"
    assert [step for step, _ in history(config, run_id)["train_loss"]] == list(range(1, 14))

    recorder = Recorder()
    resumed = run_training(config, [recorder])
    assert list(recorder.steps) == list(range(11, 21))
    assert resumed.run_id == run_id != whole.run_id
    assert client.get_run(run_id).info.status == "FINISHED"
    assert resumed.config_hash == whole.config_hash

    # Every step once, with the values of the run that was never interrupted.
    expected, actual = history(config, whole.run_id), history(config, run_id)
    assert [step for step, _ in actual["train_loss"]] == list(range(1, 21))
    assert [step for step, _ in actual["val_loss"]] == [0, 10, 20]
    assert [step for step, _ in actual["probe/cka/output"]] == [6, 12, 18, 20]
    assert actual == expected
    assert resumed.metrics == whole.metrics
    record_property("val_loss", actual["val_loss"])

    # Starting the finished run once more neither trains, nor logs, nor registers again.
    again = run_training(config, [Recorder()])
    assert again.metrics == resumed.metrics
    assert again.registered_version == resumed.registered_version
    assert history(config, run_id) == actual
    assert len(client.search_model_versions("name='lorascope-smoke'")) == 2
