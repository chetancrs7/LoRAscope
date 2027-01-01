"""Probes inside a short training on the released weights and real EEG, on the GPU."""

import json
import pickle
from pathlib import Path

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from lorascope.training.train import run_training
from tests import data_tools
from tests.training_tools import CONDITION, history, require_everything, smoke_config

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

STEPS = [25, 50]
FILES = {"cka_matrix.npy", "layer_order.json", "jsd_heatmap.npz", "linear_probes.pkl",
         "delta_spectra.npz", "summary.json"}  # fmt: skip


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The run's settings, its result, and a folder with a copy of its probe artifacts."""
    require_everything()
    folder = tmp_path_factory.mktemp("probes")
    config = smoke_config(
        folder,
        **{"max_steps": 50, "eval_every_steps": 25, "save_every_steps": 50,
           "probes.every_n_steps": 25},
    )  # fmt: skip
    result = run_training(config)
    (folder / "copy").mkdir()
    artifacts = MlflowClient().download_artifacts(result.run_id, "probes", str(folder / "copy"))
    return config, result, artifacts


def test_metrics_are_on_the_training_run_at_the_right_steps(run, record_property):
    config, result, _ = run
    metrics = history(config, result.run_id)
    probes = {name: values for name, values in metrics.items() if name.startswith("probe/")}
    assert [step for step, _ in metrics["train_loss"]] == list(range(1, 51))
    for name, values in probes.items():
        assert [step for step, _ in values] == STEPS, name
        assert np.isfinite([value for _, value in values]).all(), name

    # 6 blocks with 2 layers each, and the final output
    kinds = {
        "cka/": 13, "procrustes/": 13, "procrustes_relative/": 13, "jsd/": 6,
        "linear_probe/accuracy_": 13, "linear_probe/base_accuracy_": 13,
        "linear_probe/chance": 1, "weight_delta/frobenius/": 7,
    }  # fmt: skip
    found = {kind: sum(name.startswith(f"probe/{kind}") for name in probes) for kind in kinds}
    assert found == kinds and len(probes) == sum(kinds.values())
    assert "probe/cka/block_0_attention" in probes and "probe/cka/output" in probes
    assert mlflow.active_run() is None
    runs = MlflowClient().search_runs([MlflowClient().get_run(result.run_id).info.experiment_id])
    assert [entry.info.run_id for entry in runs] == [result.run_id]  # no run of its own

    # The adapter grows, and the encoder moves away from the frozen one.
    for name in ("weight_delta/frobenius/block_0", "procrustes/output", "jsd/block_5_attention"):
        first, last = (value for _, value in probes[f"probe/{name}"])
        assert 0 < first < last, name
    assert 0 < probes["probe/cka/output"][-1][1] < 1
    record_property("probe_metrics", sorted(probes))


def test_artifacts_are_complete_and_small(run, record_property):
    config, result, folder = run
    paths = sorted(path for path in Path(folder).rglob("*") if path.is_file())
    expected = {f"step_{step:06d}/{name}" for step in STEPS for name in FILES}
    assert {path.relative_to(folder).as_posix() for path in paths} == expected
    assert sum(path.stat().st_size for path in paths) < 500_000
    record_property("probe_artifacts", sorted(expected))

    metrics = history(config, result.run_id)
    for step in STEPS:
        files = Path(folder) / f"step_{step:06d}"
        summary = json.loads((files / "summary.json").read_text())
        assert summary["step"] == step
        assert summary["config"] == config.probes.model_dump(mode="json")
        for name, value in summary["metrics"].items():
            assert dict(metrics[f"probe/{name}"])[step] == value
        matrix, layers = (
            np.load(files / "cka_matrix.npy"),
            json.loads((files / "layer_order.json").read_text()),
        )
        assert matrix.shape == (len(layers), len(layers)) == (13, 13)
        assert matrix[-1, -1] == pytest.approx(summary["metrics"]["cka/output"])
        with np.load(files / "jsd_heatmap.npz") as file:
            assert file["jsd"].shape == (6, 2)
        with np.load(files / "delta_spectra.npz") as file:
            assert len(file.files) == 24 + ("input/patch_projection" in file.files)
            assert all(file[name].shape == (config.lora.rank,) for name in file.files)
        probes = pickle.loads((files / "linear_probes.pkl").read_bytes())
        assert probes["step"] == step and list(probes["models"]) == layers


def test_the_newest_files_are_also_kept_locally(run):
    config, result, _ = run
    folder = config.probes.output_dir / result.run_id
    assert {path.name for path in folder.iterdir()} == FILES
    assert json.loads((folder / "summary.json").read_text())["step"] == 50


def test_the_settings_are_logged_as_parameters(run):
    params = MlflowClient().get_run(run[1].run_id).data.params
    assert params["probes.every_n_steps"] == "25" and params["probes.cka.kernel"] == "linear"
    assert params["probes.layer_ablation.enabled"] == "False"


def test_the_validation_windows_are_the_probes_input(run):
    """All 46 windows of the condition are classified, and nothing from the training split."""
    _, _, folder = run
    summary = json.loads((Path(folder) / "step_000050/summary.json").read_text())
    assert summary["windows"] == len(np.load(data_tools.tensor_file(CONDITION, "val"))["labels"])
