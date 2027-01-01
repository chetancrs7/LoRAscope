"""A small MLflow store, corpus and encoder for the tests of the API.

``small_world`` needs neither the released weights nor the data nor a GPU. ``real_world`` needs
all three. Both register adapters that were never trained.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import tensorflow as tf
from mlflow import MlflowClient

from lorascope.api.cache import WEIGHTS_FILE
from lorascope.api.settings import APISettings
from lorascope.data.config import SPLITS
from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, LoRAConfig, inject_lora, load_lora_config, lora_layers
from lorascope.training import tracking
from tests import data_tools
from tests.parity_tools import REFS, WEIGHTS
from tests.small_encoder import INPUTS, SPACES, TIMES, write_checkpoint, write_refs
from tests.training_tools import require_everything

COUNTS = {"train": 6, "val": 24, "test": 5}
ONE, TWO, ZERO = "lorascope-one", "lorascope-two", "lorascope-zero"


@dataclass(frozen=True)
class World:
    """What a server has, and what a request can name."""

    settings: APISettings
    condition: str
    encoder: Encoder
    #: By registered name and version.
    adapters: dict[tuple[str, str], LoRAAdapter]

    def windows(self, split: str, indices: list[int]) -> dict[str, Any]:
        """The encoder's inputs, read without the code of the API."""
        manifest = json.loads(self.settings.manifest_path.read_text())
        entry = next(c for c in manifest["conditions"] if c["name"] == self.condition)
        path = self.settings.data_root.parent / entry["files"][split]["path"]
        with np.load(path) as file:
            return {
                "x": file["inputs"][indices],
                "channel_positions": file["channel_positions"][indices],
            }


def api_settings(folder: Path, **values: Any) -> APISettings:
    """Settings that keep all files in ``folder`` and ignore the environment."""
    defaults: dict[str, Any] = {
        "tracking_uri": f"file:{folder / 'mlruns'}",
        "data_root": folder / "data",
        "manifest_path": folder / "data/manifest.json",
        "encoder_weights_dir": folder / "weights",
        "artifact_dir": folder / "results",
        "download_dir": folder / "downloads",
        "git_sha": "abc",
        "encoder_repo_sha": "def",
    }
    return APISettings(_env_file=None, **{**defaults, **values})


def write_corpus(folder: Path, name: str = "rest", modality: str = "eeg") -> None:
    """One condition with random windows, as Phase 4 would write it."""
    config, channels = INPUTS[modality], SPACES[modality]
    files, splits, start = {}, {}, 0
    rng = np.random.default_rng(3)
    for split, count in COUNTS.items():
        shape = (count, channels, TIMES * config.patch_samples)
        path = Path("data/processed") / name / f"{split}.npz"
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        labels = np.arange(count) % 2
        x = np.cumsum(rng.standard_normal(shape, np.float32), axis=-1) / 4
        x[labels == 1, :2] *= 3
        positions = rng.uniform(-0.08, 0.08, (channels, 3)).astype(np.float32)
        np.savez_compressed(
            folder / path,
            inputs=x,
            channel_positions=np.stack([positions] * count),
            labels=labels,
        )
        files[split] = {
            "path": path.as_posix(),
            "sha256": "0" * 64,
            "size_bytes": (folder / path).stat().st_size,
            "input_shape": shape,
        }
        splits[split] = {
            "subjects": [f"secret-{split}"],
            "num_windows": count,
            "label_counts": {"a": count},
            "window_ranges": [[start, start + count]],
        }
        start += count
    manifest = data_tools.small_manifest()
    condition = manifest["conditions"][0]
    condition |= {"name": name, "modality": modality, "num_windows": start, "files": files}
    condition |= {"splits": splits, "subjects": [f"secret-{split}" for split in SPLITS]}
    condition["encoder_input_shape"] = [None, *shape[1:]]
    condition["channel_position_shape"] = [None, channels, 3]
    (folder / "data/manifest.json").write_text(json.dumps(manifest))


def make_adapter(
    name: str, encoder: Encoder, config: LoRAConfig, seed: int, refs: Path, size: float = 0.3
) -> LoRAAdapter:
    """An adapter with random weights. A ``size`` of 0 gives one that changes nothing."""
    adapted = inject_lora(encoder, config)
    rng = np.random.default_rng(seed)
    for layer in lora_layers(adapted).values():
        layer.B.assign(rng.normal(0, 1, layer.B.shape) * size)
    metadata = {"config_hash": f"hash-{seed}"}
    return LoRAAdapter.from_encoder(name, adapted, training_metadata=metadata, refs=refs)


def register(folder: Path, adapter: LoRAAdapter, name: str) -> str:
    """Log an adapter as a training run does it, and make it the newest version."""
    tracking.connect(f"file:{folder / 'mlruns'}")
    mlflow.set_experiment("training")
    with mlflow.start_run(run_name=adapter.name) as run:
        tracking.log_adapter(adapter, folder / "adapters" / adapter.name)
        tracking.log_final_metrics({"final_loss": 0.5, "train_loss": 0.7})
    uri = f"runs:/{run.info.run_id}/adapter"
    version = str(mlflow.register_model(uri, name, tags={"adapter_name": adapter.name}).version)
    MlflowClient().set_registered_model_alias(name, "newest", version)
    return version


def register_all(
    folder: Path, encoder: Encoder, config: LoRAConfig, refs: Path, size: float
) -> dict[tuple[str, str], LoRAAdapter]:
    """Two versions of one adapter, another adapter, and one that changes nothing."""
    adapters = {}
    wanted = [(ONE, "one-a", size), (ONE, "one-b", size), (TWO, "two", size), (ZERO, "zero", 0)]
    for seed, (name, own_name, scale) in enumerate(wanted):
        adapter = make_adapter(own_name, encoder, config, seed, refs, scale)
        adapters[name, register(folder, adapter, name)] = adapter
    return adapters


def small_world(folder: Path, **values: Any) -> World:
    weights = folder / "weights" / WEIGHTS_FILE
    weights.parent.mkdir(parents=True)
    encoder = Encoder(write_checkpoint(weights, "eeg"), "eeg")
    write_refs(folder)
    write_corpus(folder)
    config = LoRAConfig(rank=2, alpha=4, dropout=0, target_modules=("wq", "wv", "patch_projection"))
    adapters = register_all(folder, encoder, config, folder, 0.3)
    return World(api_settings(folder, **values), "rest", encoder, adapters)


def real_world(folder: Path, **values: Any) -> World:
    require_everything()
    with tf.device("GPU"):
        encoder = Encoder(WEIGHTS, "eeg")
        config = load_lora_config(data_tools.ROOT / "configs/lora/eeg_rest_pd.yaml")
        adapters = register_all(folder, encoder, config, REFS, 0.05)
    data = {
        "data_root": data_tools.ROOT / "data",
        "manifest_path": data_tools.ROOT / "data/manifest.json",
        "encoder_weights_dir": WEIGHTS.parents[1],
    }
    return World(api_settings(folder, **{**data, **values}), "eeg_rest_pd", encoder, adapters)
