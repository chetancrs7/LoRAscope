"""Writes encoders as SavedModels for TensorFlow Serving.

A SavedModel holds the weights of the encoder, which are licensed under CC BY-NC 4.0. It belongs
below ``outputs/`` and never into Git or a Docker image.

``python -m lorascope.serving.export --modality eeg`` writes the frozen encoder.
"""

import argparse
import datetime
import json
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import tensorflow as tf

from lorascope.api.cache import WEIGHTS_FILE
from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, apply_adapter
from lorascope.lora.adapter import REFS, Provenance, read_provenance

SIGNATURE = "serving_default"
METADATA_FILE = "metadata.json"
BASE_DIR = Path("outputs/serving/encoder_base")
#: TensorFlow Serving is told to serve this version of the frozen encoder.
BASE_VERSION = 1

Array = npt.NDArray[np.float32]


class ServingModule(tf.Module):
    """An encoder with one named signature, which is all that TensorFlow Serving needs.

    ``inputs`` is the signal, ``(batch, channels, samples)``. Every modality but fMRI also needs
    ``channel_positions``, ``(batch, channels, columns)``, as described in ``Encoder``. The result
    ``outputs`` is the ``(batch, tokens, dim)`` output of the encoder. Layer activations and
    attention maps are not part of it.

    For fMRI, the scans must be evenly spaced, because times cannot be given.
    """

    def __init__(self, encoder: Encoder) -> None:
        super().__init__(name="serving")
        if encoder.model is None:
            raise ValueError("an encoder that was loaded from a SavedModel cannot be exported")
        # The TensorFlow variables and not the Keras layer that holds them. Keras would store each
        # variable twice and restore only the copy that no graph uses, which TensorFlow's own
        # loader hides, but TensorFlow Serving does not.
        self.weights = [variable.value for variable in encoder.model.weights]

        signal = tf.TensorSpec((None, None, None), tf.float32, "inputs")
        if columns := encoder.config.input.position_columns:
            positions = tf.TensorSpec((None, None, columns), tf.float32, "channel_positions")
            self.input_specs = {"inputs": signal, "channel_positions": positions}
            self.serve = tf.function(
                lambda inputs, channel_positions: {
                    "outputs": encoder({"x": inputs, "channel_positions": channel_positions})
                },
                input_signature=[signal, positions],
            )
        else:
            self.input_specs = {"inputs": signal}
            self.serve = tf.function(
                lambda inputs: {"outputs": encoder({"x": inputs})}, input_signature=[signal]
            )


def list_versions(folder: Path) -> list[int]:
    """The versions in a model's folder. Folders that are not a number are ignored, as
    TensorFlow Serving does."""
    if not folder.is_dir():
        return []
    return sorted(int(p.name) for p in folder.iterdir() if p.name.isdecimal() and p.is_dir())


def export_encoder_savedmodel(
    encoder: Encoder,
    output_dir: Path,
    *,
    version: int | None = None,
    adapter: Mapping[str, str | None] | None = None,
    provenance: Provenance | None = None,
) -> Path:
    """Write ``encoder`` to ``<output_dir>/<version>/``, and return that folder.

    ``version`` is by default one more than the highest that exists. ``metadata.json`` in the
    folder says what the model is. ``provenance`` is read from ``~/refs`` if it is not given.

    The folder gets its name when it is complete, so TensorFlow Serving never loads half of it.
    """
    version = version or max(list_versions(output_dir), default=0) + 1
    target = output_dir / str(version)
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    provenance = provenance or read_provenance(encoder)
    module = ServingModule(encoder)
    settings = encoder.config.input
    metadata = {
        "modality": settings.modality,
        "encoder_name": encoder.config.model_name,
        "encoder_sha": provenance.encoder_sha,
        "encoder_repo_sha": provenance.encoder_repo_sha,
        "adapter": None if adapter is None else dict(adapter),
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "signature_key": SIGNATURE,
        "input_spec": {name: _describe(spec) for name, spec in module.input_specs.items()},
        "output_spec": {"outputs": _describe(tf.TensorSpec((None, None, encoder.config.dim)))},
        "sample_rate": settings.sample_rate,
        "samples_per_token": settings.patch_samples,
    }

    temporary = output_dir / f".tmp-{uuid.uuid4().hex}"
    try:
        tf.saved_model.save(module, str(temporary), signatures={SIGNATURE: module.serve})
        text = json.dumps(metadata, indent=2) + "\n"
        (temporary / METADATA_FILE).write_text(text, encoding="utf-8")
        temporary.rename(target)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return target


def export_adapter_baked_savedmodel(
    base_weights_dir: Path,
    adapter: LoRAAdapter,
    modality: str,
    output_dir: Path,
    *,
    registered: tuple[str, str] | None = None,
) -> Path:
    """Write the encoder with ``adapter`` as one SavedModel, and return its folder.

    ``base_weights_dir`` is ``~/refs/weights``. ``registered`` is the name and version of the
    adapter in MLflow. ``ValueError`` if the adapter does not fit the encoder.
    """
    encoder = Encoder(base_weights_dir / WEIGHTS_FILE, modality)
    name, version = registered or (adapter.name, None)
    return export_encoder_savedmodel(
        apply_adapter(encoder, adapter),
        output_dir,
        adapter={"name": name, "version": version},
        provenance=Provenance(adapter.encoder_sha, adapter.encoder_repo_sha),
    )


def read_metadata(savedmodel_dir: Path) -> dict[str, Any]:
    """What ``metadata.json`` says about a SavedModel."""
    values: dict[str, Any] = json.loads((savedmodel_dir / METADATA_FILE).read_text("utf-8"))
    return values


def verify_savedmodel_roundtrip(
    savedmodel_dir: Path, reference_input: Array | Mapping[str, Array]
) -> dict[str, Array]:
    """Load a SavedModel, and return what its signature computes for ``reference_input``: the
    signal alone, or a mapping with the names in ``ServingModule``.

    This uses a session, as TensorFlow Serving does. ``tf.saved_model.load`` also accepts models
    that TensorFlow Serving cannot run.
    """
    # As in Encoder: TF32 would cost about two decimal digits on a GPU.
    tf.config.experimental.enable_tensor_float_32_execution(False)
    given = reference_input if isinstance(reference_input, Mapping) else {"inputs": reference_input}
    v1 = tf.compat.v1
    with tf.Graph().as_default() as graph, v1.Session(graph=graph) as session:
        loaded = v1.saved_model.load(session, [tf.saved_model.SERVING], str(savedmodel_dir))
        signature = loaded.signature_def[SIGNATURE]
        feed = {signature.inputs[name].name: value for name, value in given.items()}
        fetches = {name: tensor.name for name, tensor in signature.outputs.items()}
        outputs: dict[str, Array] = session.run(fetches, feed)
    return outputs


def _describe(spec: tf.TensorSpec) -> dict[str, Any]:
    return {"shape": spec.shape.as_list(), "dtype": spec.dtype.name}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the frozen encoder.")
    parser.add_argument("--modality", default="eeg")
    parser.add_argument("--serving-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=REFS / "weights")
    arguments = parser.parse_args(argv)
    target = arguments.serving_dir / str(BASE_VERSION)
    if target.exists():
        found = read_metadata(target)["modality"]
        if found != arguments.modality:
            parser.error(f"{target} holds the encoder for {found}. Delete it first")
        print(f"{target} already exists.")
        return
    encoder = Encoder(arguments.weights_dir / WEIGHTS_FILE, arguments.modality)
    export_encoder_savedmodel(encoder, arguments.serving_dir, version=BASE_VERSION)
    print(f"Exported the frozen {arguments.modality} encoder to {target}.")


if __name__ == "__main__":
    main()
