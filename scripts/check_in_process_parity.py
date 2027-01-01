"""Compares TensorFlow Serving with the encoder in this process, on a real window.

``python -m scripts.check_in_process_parity encoder_base encoder_champion`` sends one window of
the corpus to each model, and computes the same with ``Encoder`` and the adapter from MLflow. It
fails if an output differs by more than 1e-4. ``metadata.json`` of the newest version says which
modality and adapter that is.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from lorascope.api.cache import WEIGHTS_FILE
from lorascope.api.corpus import Corpus
from lorascope.api.registry import AdapterRegistryClient
from lorascope.api.schemas import ConditionRef
from lorascope.api.settings import APISettings
from lorascope.encoder import Encoder
from lorascope.lora import apply_adapter
from lorascope.serving.client import TFServingClient
from lorascope.serving.export import list_versions, read_metadata

LIMIT = 1e-4


def compare(
    model: str, serving: TFServingClient, serving_root: Path, settings: APISettings
) -> float:
    """The largest difference of one value."""
    version = list_versions(serving_root / model)[-1]
    metadata = read_metadata(serving_root / model / str(version))
    encoder = Encoder(settings.encoder_weights_dir / WEIGHTS_FILE, metadata["modality"])
    if adapter := metadata["adapter"]:
        registry = AdapterRegistryClient(settings.tracking_uri, download_dir=settings.download_dir)
        encoder = apply_adapter(encoder, registry.load_adapter(adapter["name"], adapter["version"]))

    corpus = Corpus(settings.manifest_path, settings.data_root)
    conditions = corpus.manifest().conditions
    condition = next(c for c in conditions if c.modality == metadata["modality"])
    windows = corpus.load(ConditionRef(name=condition.name, batch_size=1)).windows
    windows = {name: windows[name] for name in ("x", "channel_positions")}
    prepared = {name: tensor.numpy() for name, tensor in encoder.prepare(windows).items()}
    expected = encoder(windows).numpy()
    inputs = {"inputs": prepared["x"]}
    if "channel_positions" in metadata["input_spec"]:
        inputs["channel_positions"] = prepared["channel_positions"]
    actual = serving.predict(model, inputs, version)
    if actual.shape != expected.shape:
        raise ValueError(f"{model} returned the shape {actual.shape}, not {expected.shape}")
    spec = metadata["output_spec"]["outputs"]["shape"]
    if any(size not in (None, found) for size, found in zip(spec, actual.shape, strict=True)):
        raise ValueError(f"{model} returned the shape {actual.shape}, but its metadata say {spec}")
    if not np.abs(expected).max() > 0.1:
        raise ValueError("the window is empty, so the comparison would prove nothing")
    difference = float(np.abs(actual - expected).max())
    label = f"{adapter['name']}@{adapter['version']}" if adapter else "no adapter"
    print(
        f"{model} version {version} ({metadata['modality']}, {label}) on {condition.name}: "
        f"output {actual.shape}, max_abs_diff {difference:.2e}"
    )
    return difference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--tfserving-url", default="http://localhost:8501")
    parser.add_argument("--tracking-uri", default="http://localhost:5000")
    parser.add_argument("--serving-root", type=Path, default=Path("outputs/serving"))
    arguments = parser.parse_args()
    settings = APISettings(tracking_uri=arguments.tracking_uri)
    with TFServingClient(arguments.tfserving_url) as serving:
        differences = [
            compare(model, serving, arguments.serving_root, settings) for model in arguments.models
        ]
    if max(differences) < LIMIT:
        return 0
    print(f"ERROR: the limit is {LIMIT:g}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
