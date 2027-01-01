"""The settings, the runner and the callback, on a small random encoder."""

import json
import pickle

import mlflow
import numpy as np
import pytest
import tensorflow as tf
from mlflow import MlflowClient
from pydantic import ValidationError
from scipy.spatial.distance import jensenshannon

from lorascope.encoder.input_layers import INVALID
from lorascope.lora import LoRAAdapter, apply_adapter, lora_layers
from lorascope.probes import activations
from lorascope.probes.cka import linear_cka
from lorascope.probes.config import ProbeConfig
from lorascope.probes.linear_probe import probe_all_layers
from lorascope.probes.procrustes import procrustes_distance
from lorascope.probes.run import load_adapter
from lorascope.probes.runner import FILES, ProbeRunner, probe_windows
from lorascope.training import mlflow_flavour, tracking
from lorascope.training.callbacks import MechanisticProbeCallback
from lorascope.training.config import load_config
from tests.small_encoder import DIM, HEADS
from tests.training_tools import CONFIGS, Recorder, small_dataset, small_trainer, smoke_config

pytestmark = pytest.mark.unit

LAYERS = ("block_0/attention", "block_0/mlp", "block_1/attention", "block_1/mlp", "output")
FULL = ProbeConfig.model_validate({"batch_size": 6, "layer_ablation": {"enabled": True}})


def in_folder(folder, config=FULL):
    return config.model_copy(update={"output_dir": folder})


@pytest.fixture(scope="module")
def trainer(tmp_path_factory):
    trainer = small_trainer(tmp_path_factory.mktemp("probes"), max_steps=20)
    trainer.train()
    return trainer


@pytest.fixture(scope="module")
def windows():
    windows = probe_windows(small_dataset("eeg", 30, 5), FULL)
    # Some windows have padded channels, whose tokens are zero.
    windows["x"][::2, 3:] = 0
    windows["channel_positions"][::2, 3:] = INVALID
    return windows


@pytest.fixture(scope="module")
def result(trainer, windows, tmp_path_factory):
    folder = tmp_path_factory.mktemp("output")
    runner = ProbeRunner(in_folder(folder), trainer.encoder, trainer.adapted, name="x")
    return {**runner.run(windows, 20), "folder": folder / "x", "runner": runner}


def test_default_settings(tmp_path):
    """The defaults in the code are those of configs/train/base.yaml."""
    config = smoke_config(tmp_path)
    assert config.probes == ProbeConfig(every_n_steps=10, output_dir=tmp_path / "probes")
    assert load_config(CONFIGS / "eeg_oddball.yaml").probes == ProbeConfig()
    assert not ProbeConfig().layer_ablation.enabled


@pytest.mark.parametrize(
    "values",
    [
        {"extra": 1},
        {"cka": {"kernel": "poly"}},
        {"cka": {"sigma": 0}},
        {"every_n_steps": 0},
        {"layer_names": []},
        {"layer_names": ["output", "output"]},
        {"attention_divergence": {"reduce": "sum"}},
        {"linear_probe": {"cv_folds": 1}},
        {"linear_probe": {"C": -1}},
        {"layer_ablation": {"layer_indices": "some"}},
        {"layer_ablation": {"layer_indices": [-2]}},
    ],
)
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValidationError):
        ProbeConfig.model_validate(values)


def test_metric_names(result):
    flat = [name.replace("/", "_") for name in LAYERS]
    blocks = ["input", "block_0", "block_1"]
    expected = {f"{kind}/{name}" for name in flat for kind in ("cka", "procrustes")}
    expected |= {f"procrustes_relative/{name}" for name in flat}
    expected |= {f"linear_probe/{kind}_{name}" for name in flat
                 for kind in ("accuracy", "base_accuracy")}  # fmt: skip
    expected |= {"linear_probe/chance", "jsd/block_0_attention", "jsd/block_1_attention"}
    expected |= {f"weight_delta/frobenius/{name}" for name in blocks}
    expected |= {f"ablation/{kind}_{name}" for name in blocks
                 for kind in ("cka_delta", "output_cka_delta", "probe_delta")}  # fmt: skip
    assert set(result["metrics"]) == expected
    assert all(isinstance(v, float) and np.isfinite(v) for v in result["metrics"].values())


def test_values_come_from_the_valid_tokens(trainer, windows, result):
    inputs = {name: windows[name][activations.evenly_spaced(30, 6)]
              for name in ("x", "channel_positions")}  # fmt: skip
    tokens = [
        encoder.get_layer_activations(inputs, LAYERS)
        for encoder in (trainer.encoder, trainer.adapted)
    ]
    channels = (inputs["channel_positions"] != np.float32(INVALID)).any(axis=-1)
    valid = np.repeat(channels, 3, axis=1)
    assert not valid.all()
    metrics = result["metrics"]
    for name in LAYERS:
        base, adapted = (x[name].numpy()[valid] for x in tokens)
        flat = name.replace("/", "_")
        assert metrics[f"cka/{flat}"] == pytest.approx(float(linear_cka(base, adapted)), abs=1e-5)
        distance = float(procrustes_distance(base, adapted))
        assert metrics[f"procrustes/{flat}"] == pytest.approx(distance, rel=1e-3)
        spread = np.sqrt(base.var(axis=0).sum())
        assert metrics[f"procrustes_relative/{flat}"] == pytest.approx(distance / spread, rel=1e-3)

    maps = [e.get_attention_maps(inputs) for e in (trainer.encoder, trainer.adapted)]
    rows = np.concatenate([valid, np.ones((6, 4), bool)], axis=1)
    for block, row in enumerate(result["artifacts"]["jsd_heatmap.npz"]["jsd"]):
        p, q = (x[f"block_{block}"].numpy().astype(np.float64) for x in maps)
        for head in range(HEADS):
            pairs = p[:, head][rows], q[:, head][rows]
            expected = (jensenshannon(*pairs, axis=-1) ** 2).mean()
            assert row[head] == pytest.approx(expected, rel=0.02, abs=1e-9)
        assert metrics[f"jsd/block_{block}_attention"] == pytest.approx(row.mean())

    pooled = trainer.adapted.get_layer_activations({name: windows[name] for name in inputs}, LAYERS)
    probes = probe_all_layers(pooled, windows["label"], LAYERS)
    for name in LAYERS:
        flat = name.replace("/", "_")
        assert metrics[f"linear_probe/accuracy_{flat}"] == pytest.approx(probes["per_layer"][name])


def test_artifacts(result):
    folder = result["folder"]
    names = {"cka_matrix.npy", "layer_order.json", "jsd_heatmap.npz", "linear_probes.pkl",
             "delta_spectra.npz", "ablation.json", "summary.json"}  # fmt: skip
    assert {path.name for path in folder.iterdir()} == set(result["artifacts"]) == names
    assert names < set(FILES)
    assert sum(path.stat().st_size for path in folder.iterdir()) < 100_000
    matrix = np.load(folder / "cka_matrix.npy")
    assert matrix.shape == (5, 5)
    assert json.loads((folder / "layer_order.json").read_text()) == list(LAYERS)
    for i, name in enumerate(LAYERS):
        assert result["metrics"][f"cka/{name.replace('/', '_')}"] == pytest.approx(matrix[i, i])
    with np.load(folder / "jsd_heatmap.npz") as file:
        assert file["jsd"].shape == (2, HEADS) and file["blocks"].tolist() == ["block_0", "block_1"]
    with np.load(folder / "delta_spectra.npz") as file:
        assert len(file.files) == 9 and all(file[name].shape == (4,) for name in file.files)
    probes = pickle.loads((folder / "linear_probes.pkl").read_bytes())
    assert list(probes["models"]) == list(LAYERS)
    assert probes["models"]["output"].predict(np.zeros((1, DIM))).shape == (1,)
    assert json.loads((folder / "summary.json").read_text())["metrics"] == result["metrics"]


def test_portions_do_not_change_the_result(trainer, windows, result, tmp_path, monkeypatch):
    monkeypatch.setattr(activations, "MAX_TOKEN_PAIRS", 1)
    again = ProbeRunner(in_folder(tmp_path), trainer.encoder, trainer.adapted)
    metrics = again.run(windows, 20)["metrics"]
    for name, value in result["metrics"].items():
        assert metrics[name] == pytest.approx(value, rel=1e-3, abs=1e-6), name


def test_a_saved_adapter_gives_the_same(trainer, windows, result, tmp_path):
    adapter = LoRAAdapter.load(trainer.adapter_dir)
    runner = ProbeRunner(in_folder(tmp_path), trainer.encoder, adapter)
    assert runner.run(windows, 20)["metrics"] == result["metrics"]
    assert (tmp_path / adapter.name / "summary.json").exists()
    assert not lora_layers(trainer.encoder)


def test_the_command_loads_every_kind_of_folder(trainer, tmp_path):
    adapter = LoRAAdapter.load(trainer.adapter_dir)
    adapter.save(tmp_path / "plain")
    mlflow_flavour.save_model(adapter, tmp_path / "mlflow")
    for folder in ("plain", "mlflow"):
        loaded = load_adapter(str(tmp_path / folder))
        assert loaded.name == adapter.name
        for path, delta in adapter.deltas().items():
            np.testing.assert_array_equal(loaded.deltas()[path], delta)


def test_options(trainer, windows, tmp_path):
    settings = {
        "batch_size": 4, "layer_names": ["output"], "max_tokens": 20,
        "cka": {"kernel": "rbf"}, "procrustes": {"enabled": False},
        "attention_divergence": {"reduce": "per_head"}, "weight_delta": {"enabled": False},
        "linear_probe": {"pooling": "last"}, "layer_ablation": {"enabled": True,
        "layer_indices": [1]},
    }  # fmt: skip
    config = ProbeConfig.model_validate(settings)
    runner = ProbeRunner(in_folder(tmp_path, config), trainer.encoder, trainer.adapted)
    result = runner.run(windows, 1)
    heads = {f"jsd/block_{b}_attention_head_{h}" for b in range(2) for h in range(HEADS)}
    assert set(result["metrics"]) == heads | {
        "cka/output", "linear_probe/accuracy_output", "linear_probe/base_accuracy_output",
        "linear_probe/chance", "ablation/cka_delta_block_1", "ablation/output_cka_delta_block_1",
        "ablation/probe_delta_block_1",
    }  # fmt: skip
    assert result["artifacts"]["summary.json"]["tokens"] == 20


def test_without_labels_the_linear_probe_is_skipped(trainer, windows, tmp_path):
    unlabelled = {name: values for name, values in windows.items() if name != "label"}
    config = in_folder(tmp_path, ProbeConfig())
    runner = ProbeRunner(config, trainer.encoder, trainer.adapted)
    result = runner.run(unlabelled, 1)
    assert not any(name.startswith("linear_probe") for name in result["metrics"])
    assert "linear_probes.pkl" not in result["artifacts"]
    assert result["artifacts"]["linear_probes_skipped.json"] == {"reason": "no labels"}
    given = ProbeRunner(config, trainer.encoder, trainer.adapted, windows["label"])
    assert "linear_probe/accuracy_output" in given.run(unlabelled, 1)["metrics"]
    # The files of the first run that no longer apply are gone.
    files = {path.name for path in (tmp_path / "unnamed").iterdir()}
    assert "linear_probes.pkl" in files and "linear_probes_skipped.json" not in files


def test_unsuitable_encoders_and_layers(trainer):
    with pytest.raises(ValueError, match="frozen"):
        ProbeRunner(ProbeConfig(), trainer.encoder, trainer.encoder)
    with pytest.raises(ValueError, match="unknown layers"):
        ProbeRunner(ProbeConfig(layer_names=("block_9",)), trainer.encoder, trainer.adapted)
    config = ProbeConfig.model_validate({"layer_ablation": {"layer_indices": [2]}})
    with pytest.raises(ValueError, match="cannot ablate"):
        ProbeRunner(config, trainer.encoder, trainer.adapted)


def test_windows_are_evenly_spaced():
    dataset = tf.data.Dataset.range(100).map(lambda i: {"x": i})
    config = ProbeConfig.model_validate({"linear_probe": {"max_windows": 12}})
    assert probe_windows(dataset, config)["x"].tolist() == list(range(0, 100, 9))
    few = config.model_copy(update={"batch_size": 500})
    assert probe_windows(dataset, few)["x"].tolist() == list(range(100))


@pytest.fixture
def mlflow_run(tmp_path):
    tracking.connect(f"file:{tmp_path / 'mlruns'}")
    mlflow.set_experiment("probes")
    with mlflow.start_run() as run:
        yield run


def test_results_are_logged_to_the_run(trainer, windows, result, mlflow_run, tmp_path):
    runner = ProbeRunner(in_folder(tmp_path), trainer.encoder, trainer.adapted)
    for step in (10, 20):
        runner.run(windows, step, mlflow_run)
    client, run_id = MlflowClient(), mlflow_run.info.run_id
    logged = client.get_run(run_id).data.metrics
    assert logged == {f"probe/{name}": value for name, value in result["metrics"].items()}
    for name in logged:
        assert [entry.step for entry in client.get_metric_history(run_id, name)] == [10, 20]
    assert [entry.path for entry in client.list_artifacts(run_id)] == ["probes"]
    for step in (10, 20):
        files = client.list_artifacts(run_id, f"probes/step_{step:06d}")
        assert {entry.path.split("/")[-1] for entry in files} == set(result["artifacts"])
    assert (tmp_path / run_id / "cka_matrix.npy").exists()


class FakeRunner:
    def __init__(self):
        self.steps = []

    def run(self, windows, step, mlflow_run):
        assert mlflow_run is mlflow.active_run() and len(windows["x"]) == 8
        self.steps.append(step)


def test_the_callback_runs_on_time(tmp_path):
    runner = FakeRunner()
    callback = MechanisticProbeCallback(runner, 8, small_dataset("eeg", 16, 0).batch(8))
    small_trainer(tmp_path, callback, max_steps=20).train()
    assert runner.steps == [8, 16, 20]


def test_logged_steps_are_not_probed_again(mlflow_run, tmp_path):
    """A resumed run repeats the steps after its last checkpoint."""
    tracking.log_probe_metrics({"cka/output": 0.5}, 8)
    tracking.log_step({"train_loss": 1.0}, 17)
    runner = FakeRunner()
    callback = MechanisticProbeCallback(runner, 8, small_dataset("eeg", 16, 0).batch(8))
    small_trainer(tmp_path, callback, max_steps=20).train()
    assert runner.steps == [16, 20]


def test_probes_do_not_change_the_training(tmp_path):
    """Neither the adapter, nor the losses, nor the dropout that comes after a probe."""
    plain, probed = Recorder(), Recorder()
    settings = {"lora.dropout": 0.3, "max_steps": 12}
    first = small_trainer(tmp_path, plain, name="plain", **settings)
    first.train()
    second = small_trainer(tmp_path, name="probed", **settings)
    runner = ProbeRunner(in_folder(tmp_path / "out"), second.encoder, second.adapted)
    dataset = small_dataset("eeg", 30, 5).batch(30)
    second.callbacks = [MechanisticProbeCallback(runner, 5, dataset), probed]
    second.train()
    assert probed.steps == plain.steps and probed.evals == plain.evals
    for a, b in zip(first.variables, second.variables, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.fixture(scope="module")
def other(trainer):
    """Another adapter for the same encoder."""
    adapted = apply_adapter(trainer.encoder, trainer.make_adapter())
    rng = np.random.default_rng(0)
    for layer in lora_layers(adapted).values():
        layer.B.assign(rng.normal(0, 0.3, layer.B.shape))
    return adapted


EVERYTHING = ("cka", "procrustes", "delta_similarity", "linear_probe")


def test_two_adapters_are_compared(trainer, other, windows, result, tmp_path):
    runner = ProbeRunner(in_folder(tmp_path), trainer.encoder, trainer.adapted, name="pair")
    found = runner.compare_two_adapters(trainer.adapted, other, windows, EVERYTHING)
    metrics, artifacts = found["metrics"], found["artifacts"]
    assert set(metrics) == {*EVERYTHING, "procrustes_relative"}

    inputs = {name: values for name, values in windows.items() if name != "label"}
    few = {name: values[activations.evenly_spaced(30, 6)] for name, values in inputs.items()}
    a, b = (encoder.get_layer_activations(few, LAYERS) for encoder in (trainer.adapted, other))
    valid = np.asarray(a["output"]).any(-1)
    for name in LAYERS:
        x, y = a[name].numpy()[valid], b[name].numpy()[valid]
        assert metrics["cka"][name] == pytest.approx(float(linear_cka(x, y)), abs=1e-5)
        distance = float(procrustes_distance(x, y))
        assert metrics["procrustes"][name] == pytest.approx(distance, rel=1e-4)
        size = np.sqrt(((x - x.mean(0)) ** 2).sum() / len(x))
        assert metrics["procrustes_relative"][name] == pytest.approx(distance / size, rel=1e-4)
    np.testing.assert_allclose(
        np.diag(artifacts["cka_matrix.npy"]), list(metrics["cka"].values()), rtol=1e-6
    )
    assert artifacts["layer_order.json"] == list(LAYERS)

    deltas = [
        {path: layer.lora_delta().numpy() for path, layer in lora_layers(encoder).items()}
        for encoder in (trainer.adapted, other)
    ]
    assert set(metrics["delta_similarity"]) == {*deltas[0], "overall"}
    for path in deltas[0]:
        x, y = (delta[path].ravel() for delta in deltas)
        cosine = x @ y / np.linalg.norm(x) / np.linalg.norm(y)
        assert metrics["delta_similarity"][path] == pytest.approx(cosine, abs=1e-5)

    probes = metrics["linear_probe"]
    assert set(probes) == {f"{side}/{name}" for side in "ab" for name in LAYERS} | {"chance"}
    assert probes["chance"] == result["metrics"]["linear_probe/chance"]
    for name in LAYERS:  # the same as when the first adapter is probed alone
        alone = result["metrics"][f"linear_probe/accuracy_{name.replace('/', '_')}"]
        assert probes[f"a/{name}"] == alone
    assert {path.name for path in (tmp_path / "pair").iterdir()} == set(artifacts)


def test_an_adapter_compared_with_itself(trainer, windows, tmp_path):
    runner = ProbeRunner(in_folder(tmp_path), trainer.encoder, trainer.adapted)
    found = runner.compare_two_adapters(trainer.adapted, trainer.adapted, windows)["metrics"]
    assert set(found) == {"cka", "procrustes", "procrustes_relative", "delta_similarity"}
    for name, values in found.items():
        expected = 0 if name.startswith("procrustes") else 1
        assert list(values.values()) == pytest.approx([expected] * len(values), abs=2e-3)


def test_what_cannot_be_compared_is_left_out(trainer, other, windows, tmp_path):
    nothing = apply_adapter(trainer.encoder, trainer.make_adapter())
    for layer in lora_layers(nothing).values():
        layer.B.assign(0 * layer.B)
    runner = ProbeRunner(in_folder(tmp_path), trainer.encoder, trainer.adapted)
    few = {name: values[:4] for name, values in windows.items()}
    include = ("delta_similarity", "linear_probe")
    found = runner.compare_two_adapters(other, nothing, few, include)
    assert found["metrics"] == {"delta_similarity": {}}
    assert "needs 3 windows" in found["artifacts"]["linear_probes_skipped.json"]["reason"]
