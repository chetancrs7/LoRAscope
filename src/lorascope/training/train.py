"""Trains one adapter and records the run.

``python -m lorascope.training.train -c configs/train/<name>.yaml [setting=value ...]``
"""

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import tensorflow as tf

from lorascope.data.manifest import MANIFEST, load_manifest
from lorascope.encoder import Encoder
from lorascope.lora.adapter import read_provenance
from lorascope.probes.runner import ProbeRunner, probe_windows
from lorascope.training import tracking
from lorascope.training.callbacks import (
    Callback,
    CheckpointCallback,
    LoraMLflowCallback,
    MechanisticProbeCallback,
)
from lorascope.training.config import ResolvedTrainConfig, load_config
from lorascope.training.trainer import AdapterTrainer, read_marker


@dataclasses.dataclass(frozen=True)
class TrainingResult:
    """What a finished run prints."""

    run_id: str
    experiment_name: str
    adapter_path: str
    registered_version: str | None
    aliases: tuple[str, ...]
    config_hash: str
    wall_time_s: float
    metrics: dict[str, float]


def load_datasets(config: ResolvedTrainConfig) -> dict[str, tf.data.Dataset]:
    """The training and validation windows of the condition.

    ``ValueError`` if the tensors were made with other settings than ``config.data``.
    """
    data = config.data
    described = {entry.name: entry for entry in load_manifest(MANIFEST).conditions}[data.name]
    settings = data.model_dump(mode="json")
    for name, made_with in (
        ("preprocessing", described.preprocessing),
        ("windows", described.windows),
        ("split", described.split_settings),
    ):
        if settings[name] != made_with:
            raise ValueError(f"the tensors have other {name} settings: run `make data-all`")
    datasets = {}
    for split in ("train", "val"):
        path = Path(described.files[split].path)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run `dvc pull` or `make data-all`")
        with np.load(path) as file:
            windows = {
                "x": file["inputs"],
                "channel_positions": file["channel_positions"],
                "label": file["labels"],
            }
        with tf.device("CPU"):  # the GPU has no room for a whole data set
            datasets[split] = tf.data.Dataset.from_tensor_slices(windows)
    return datasets


def make_probe_callback(trainer: AdapterTrainer) -> MechanisticProbeCallback:
    """Probes for the encoders of a trainer that is prepared, on its validation windows."""
    settings = trainer.config.probes
    windows = probe_windows(trainer.dataset["val"], settings)
    with tf.device("CPU"):
        dataset = tf.data.Dataset.from_tensors(windows)
    runner = ProbeRunner(settings, trainer.encoder, trainer.adapted)
    return MechanisticProbeCallback(runner, settings.every_n_steps, dataset)


def run_training(
    config: ResolvedTrainConfig, extra_callbacks: Sequence[Callback] = ()
) -> TrainingResult:
    """Train an adapter in an MLflow run. An interrupted run in ``checkpoint_dir`` continues."""
    start = time.perf_counter()
    encoder = Encoder(Path(config.encoder_weights).expanduser(), config.data.modality)
    datasets = load_datasets(config)
    marker = read_marker(config.checkpoint_dir)
    run_id = marker["run_id"] if marker else None
    with tracking.start_run(config, read_provenance(encoder).encoder_sha, run_id) as run:
        trainer = AdapterTrainer(config, encoder, datasets, config.lora, run_id=run.info.run_id)
        trainer.prepare()
        logger = LoraMLflowCallback()
        trainer.callbacks = [
            logger,
            *([make_probe_callback(trainer)] if config.probes.enabled else []),
            CheckpointCallback(config.save_every_steps, config.keep_last_k),
            *extra_callbacks,
        ]
        metrics = trainer.train()
    settings, version = config.tracking, logger.registered_version
    return TrainingResult(
        run_id=run.info.run_id,
        experiment_name=settings.experiment_name,
        adapter_path=str(trainer.adapter_dir),
        registered_version=f"{settings.register_name} version {version}" if version else None,
        aliases=(settings.register_alias, *settings.extra_aliases) if version else (),
        config_hash=config.config_hash(),
        wall_time_s=round(time.perf_counter() - start, 1),
        metrics=metrics,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a LoRA adapter for one condition.")
    parser.add_argument("-c", "--config", type=Path, required=True, help="the file to run")
    parser.add_argument("--cpu", action="store_true", help="allow training without a GPU")
    parser.add_argument("overrides", nargs="*", help="such as seed=1 max_steps=200 lora.rank=4")
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config, *arguments.overrides)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not arguments.cpu:
        sys.exit("TensorFlow finds no GPU. Use --cpu to train without one.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"Training {config.tracking.run_name} in {config.checkpoint_dir}", flush=True)
    print(json.dumps(dataclasses.asdict(run_training(config)), indent=2))


if __name__ == "__main__":
    main()
