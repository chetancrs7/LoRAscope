"""Probes a saved adapter.

``python -m lorascope.probes.run --adapter <folder or MLflow address> --condition <name>``
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import tensorflow as tf

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter
from lorascope.probes.runner import ProbeRunner, probe_windows
from lorascope.training import tracking
from lorascope.training.config import load_config
from lorascope.training.mlflow_flavour import load_model
from lorascope.training.train import load_datasets

CONFIGS = Path("configs/train")


def load_adapter(address: str) -> LoRAAdapter:
    """Load a folder that ``LoRAAdapter.save`` or MLflow wrote, or any MLflow address."""
    if (Path(address) / "adapter.json").exists():
        return LoRAAdapter.load(address)
    return load_model(address)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the encoder with and without an adapter.")
    parser.add_argument(
        "--adapter",
        required=True,
        help="an adapter's folder, or an address such as models:/lorascope-<condition>@newest",
    )
    parser.add_argument("--condition", required=True, help="whose recordings to use")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--output", type=Path, help="where to write files")
    parser.add_argument("--cpu", action="store_true", help="allow running without a GPU")
    parser.add_argument("overrides", nargs="*", help="such as probes.layer_ablation.enabled=true")
    arguments = parser.parse_args(argv)
    config = load_config(CONFIGS / f"{arguments.condition}.yaml", *arguments.overrides)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not arguments.cpu:
        sys.exit("TensorFlow finds no GPU. Use --cpu to run without one.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    tracking.connect(config.tracking.tracking_uri)
    adapter = load_adapter(arguments.adapter)
    encoder = Encoder(Path(config.encoder_weights).expanduser(), config.data.modality)
    settings = config.probes
    if arguments.output is not None:
        settings = settings.model_copy(update={"output_dir": arguments.output})
    runner = ProbeRunner(settings, encoder, adapter)
    windows = probe_windows(load_datasets(config)[arguments.split], settings)
    step = adapter.training_metadata.get("final_step")
    result = runner.run(windows, step if isinstance(step, int) else 0)
    summary = {
        "adapter": adapter.name,
        "trained_on": adapter.training_metadata.get("condition"),
        "condition": arguments.condition,
        "windows": len(windows["x"]),
        "files": [str(settings.output_dir / adapter.name / name) for name in result["artifacts"]],
        "metrics": {name: round(value, 6) for name, value in result["metrics"].items()},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
