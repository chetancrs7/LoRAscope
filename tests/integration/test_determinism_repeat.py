"""``make train-smoke`` twice, as separate programs: the results must be the same."""

import json
import subprocess
import sys

import pytest

from tests import data_tools
from tests.training_tools import (
    SMOKE,
    history,
    require_everything,
    smoke_config,
    subprocess_environment,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.gpu]

# The operations in use all have deterministic GPU versions, so no tolerance is needed for the
# GPU. The values below are compared exactly, which is stricter than this limit.
LIMIT = 1e-6


def start(folder, name):
    config = smoke_config(folder, name, **{"tracking.experiment_name": f"lorascope/{name}"})
    file = folder / f"{name}.yaml"
    file.write_text(config.to_yaml(), encoding="utf-8")
    command = [sys.executable, "-m", "lorascope.training.train", "-c", str(file)]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=data_tools.ROOT,
        env=subprocess_environment(),
    )
    return config, process


def test_two_runs_give_the_same_result(tmp_path, record_property):
    require_everything()
    assert SMOKE.exists()
    results, histories = [], []
    # One after the other: both would create the same MLflow store.
    for name in ("first", "second"):
        config, process = start(tmp_path, name)
        output, errors = process.communicate(timeout=300)
        assert process.returncode == 0, errors[-3000:]
        result = json.loads(output[output.index("{\n") :])
        assert result["config_hash"] == config.config_hash()
        results.append(result)
        histories.append(history(config, result["run_id"]))
    first, second = results
    assert first["run_id"] != second["run_id"]
    assert first["experiment_name"] != second["experiment_name"]
    assert first["config_hash"] == second["config_hash"]
    difference = abs(first["metrics"]["val_loss"] - second["metrics"]["val_loss"])
    record_property("val_loss_difference", difference)
    assert difference < LIMIT
    assert histories[0] == histories[1]
    assert len(histories[0]["train_loss"]) == 20
