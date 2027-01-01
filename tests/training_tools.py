"""Short training runs for the tests: on small random encoders, and on the real one."""

import os
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from mlflow import MlflowClient

from lorascope.encoder import Encoder
from lorascope.training import tracking
from lorascope.training.callbacks import Callback
from lorascope.training.config import ResolvedTrainConfig, load_config
from lorascope.training.trainer import AdapterTrainer
from tests import data_tools
from tests.parity_tools import WEIGHTS, require_device, require_weights
from tests.small_encoder import INPUTS, SPACES, TIMES, write_checkpoint, write_refs

CONFIGS = data_tools.ROOT / "configs/train"
SMOKE = CONFIGS / "smoke.yaml"
CONDITION = "eeg_rest_pd"


def smoke_config(folder: Path, name: str = "run", **overrides: Any) -> ResolvedTrainConfig:
    """The settings of ``make train-smoke``, with all results in ``folder``."""
    paths = {
        "checkpoint_dir": folder / name,
        "encoder_weights": WEIGHTS,
        "tracking.tracking_uri": f"file:{folder / 'mlruns'}",
        "probes.output_dir": folder / "probes",
    }
    return load_config(SMOKE, **{**paths, **overrides})


def require_everything() -> None:
    """Skip, or fail if ``LORASCOPE_REQUIRE`` says so, without weights, GPU or data."""
    require_weights()
    require_device("GPU")
    for split in ("train", "val"):
        data_tools.tensor_file(CONDITION, split)


def small_dataset(modality: str, windows: int, seed: int) -> tf.data.Dataset:
    """Smooth random signals. The label says which half of the channels is louder."""
    settings = INPUTS[modality]
    rng = np.random.default_rng(seed)
    channels = SPACES[modality] * settings.channels_per_patch
    x = rng.standard_normal((windows, channels, TIMES * settings.patch_samples), np.float32)
    x = np.cumsum(x, axis=-1) / 4
    labels = rng.integers(0, 2, windows)
    x[labels == 1, : channels // 2] *= 3
    positions = rng.uniform(-0.08, 0.08, (SPACES[modality], 3)).astype(np.float32)
    positions = np.repeat(positions, settings.channels_per_patch, axis=0)
    return tf.data.Dataset.from_tensor_slices(
        {"x": x, "channel_positions": np.stack([positions] * windows), "label": labels}
    )


def small_trainer(
    folder: Path, *callbacks: Callback, modality: str = "eeg", name: str = "run", **overrides: Any
) -> AdapterTrainer:
    """A trainer that is ready to train on a small random encoder, without MLflow."""
    weights = folder / f"{modality}.npz"
    if not weights.exists():
        write_checkpoint(weights, modality)
        write_refs(folder)
    settings = {"batch_size": 4, "lora.rank": 4, "lr": 1e-2, "objective.block_tokens": 2}
    config = smoke_config(folder, name, **{**settings, **overrides})
    dataset = {"train": small_dataset(modality, 18, 0), "val": small_dataset(modality, 8, 1)}
    encoder = Encoder(weights, modality)
    trainer = AdapterTrainer(
        config, encoder, dataset, config.lora, callbacks, run_id="r1", refs=folder
    )
    trainer.prepare()
    return trainer


class Recorder(Callback):
    """Keeps everything that is logged, and can stop the training like Ctrl+C does."""

    def __init__(self, stop_at: int | None = None) -> None:
        self.stop_at = stop_at
        self.steps: dict[int, dict[str, float]] = {}
        self.evals: dict[int, dict[str, float]] = {}

    def on_step_end(self, step: int, logs: Any) -> None:
        assert step not in self.steps
        self.steps[step] = dict(logs)
        if step == self.stop_at:
            raise KeyboardInterrupt

    def on_eval_end(self, step: int, logs: Any) -> None:
        assert step not in self.evals
        self.evals[step] = dict(logs)


def history(config: ResolvedTrainConfig, run_id: str) -> dict[str, list[tuple[int, float]]]:
    """Every logged value of every metric, by name, as (step, value) in the order of steps."""
    tracking.connect(config.tracking.tracking_uri)
    client = MlflowClient()
    return {
        name: sorted((entry.step, entry.value) for entry in client.get_metric_history(run_id, name))
        for name in client.get_run(run_id).data.metrics
    }


def subprocess_environment() -> dict[str, str]:
    return {**os.environ, "TF_DETERMINISTIC_OPS": "1", "TF_CPP_MIN_LOG_LEVEL": "3"}
