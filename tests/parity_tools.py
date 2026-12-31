"""Runs the TensorFlow encoder on the golden fixtures and measures how far it is from PyTorch.

The fixtures hold inputs and outputs, not weights. The weights come from the file named by
the ``LORASCOPE_WEIGHTS`` variable, or from ``~/refs/weights``. Without them, or without a
GPU, the tests that need them are skipped, unless ``LORASCOPE_REQUIRE`` contains "weights"
or "gpu": then they fail. ``make parity`` and ``make test-gpu`` set it. ``data_tools`` does
the same with "data" for the tensors that DVC tracks.
"""

import dataclasses
import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tensorflow as tf

from lorascope.encoder import Encoder

FIXTURES = Path(__file__).parent / "fixtures"
MANIFEST = json.loads((FIXTURES / "manifest.json").read_text())
CASES = {entry["file"].removesuffix(".npz"): entry for entry in MANIFEST["fixtures"]}
MODALITIES = ("eeg", "meg", "ieeg", "fnirs", "fmri")
REFS = Path.home() / "refs"
WEIGHTS = Path(
    os.environ.get("LORASCOPE_WEIGHTS", REFS / "weights/universal-brain-xtiny-npz/encoder.npz")
)
DEVICES = [pytest.param("CPU", id="cpu"), pytest.param("GPU", id="gpu", marks=pytest.mark.gpu)]

for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)


def missing(what: str, message: str) -> None:
    if what in os.environ.get("LORASCOPE_REQUIRE", ""):
        pytest.fail(message)
    pytest.skip(message)


def require_weights() -> Path:
    if not WEIGHTS.exists():
        missing(
            "weights",
            f"no weights at {WEIGHTS}: run scripts/reference/dump_weights.py in ref-torch",
        )
    return WEIGHTS


def require_device(device: str) -> None:
    if device == "GPU" and not tf.config.list_physical_devices("GPU"):
        missing("gpu", "TensorFlow finds no GPU")


@functools.cache
def _build(modality: str, device: str) -> Encoder:
    with tf.device(device):
        return Encoder(WEIGHTS, modality)


def get_encoder(modality: str, device: str) -> Encoder:
    require_weights()
    require_device(device)
    return _build(modality, device)


def load_inputs(name: str) -> dict[str, np.ndarray]:
    with np.load(FIXTURES / f"{name}.npz") as file:
        return {
            key.removeprefix("input/"): file[key] for key in file.files if key.startswith("input/")
        }


def run(modality: str, inputs: dict[str, np.ndarray], device: str) -> tuple[Any, Any, Any]:
    """The output, all activations and all attention maps, computed on ``device``."""
    encoder = get_encoder(modality, device)
    has_gpu = bool(tf.config.list_physical_devices("GPU"))
    if has_gpu:
        tf.config.experimental.reset_memory_stats("GPU:0")
        before = tf.config.experimental.get_memory_info("GPU:0")["peak"]
    with tf.device(device):
        output = encoder(inputs)
        layers = encoder.get_layer_activations(inputs, encoder.layer_names, include_registers=True)
        attention = encoder.get_attention_maps(inputs)
    # TensorFlow may place operations elsewhere without saying so. Make sure that it did not.
    assert output.device.endswith(f"{device}:0")
    if has_gpu:
        used = tf.config.experimental.get_memory_info("GPU:0")["peak"] - before
        assert (used > 0) == (device == "GPU"), f"{used} bytes of GPU memory for a {device} run"
    return output, layers, attention


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Maximum absolute differences from the reference, for one fixture on one device."""

    output: float
    output_relative: float  # Frobenius norm of the difference over that of the reference
    layers: dict[str, float]
    attention: dict[str, float]


COMPARISONS: dict[tuple[str, str], Comparison] = {}


def max_abs_diff(actual: Any, expected: np.ndarray) -> float:
    actual = np.asarray(actual)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    # A NaN would make every "difference < limit" check false, and so fail the test.
    return float(np.abs(actual - expected).max())


def compare(name: str, device: str) -> Comparison:
    """Run one fixture on one device, or return the earlier result."""
    if (name, device) in COMPARISONS:
        return COMPARISONS[name, device]
    output, layers, attention = run(CASES[name]["modality"], load_inputs(name), device)
    with np.load(FIXTURES / f"{name}.npz") as file:
        expected = {key: file[key] for key in file.files}

    # Long fixtures store a subset of the tokens. The last 4 rows are the registers, which
    # the two activations before the first block do not have.
    rows, queries = expected.get("token_rows"), expected.get("attention_rows")
    layer_diffs, attention_diffs = {}, {}
    for key, value in expected.items():
        kind, _, layer = key.partition("/")
        if kind == "layer":
            actual = layers[layer].numpy()
            if rows is not None:
                actual = actual[:, rows if layer.startswith("block_") else rows[:-4]]
            layer_diffs[layer] = max_abs_diff(actual, value)
        elif kind == "attention":
            actual = attention[layer].numpy()
            if queries is not None:
                actual = actual[:, :, queries]
            attention_diffs[layer] = max_abs_diff(actual, value)

    reference = expected["output"]
    result = Comparison(
        output=max_abs_diff(output, reference),
        output_relative=float(np.linalg.norm(output - reference) / np.linalg.norm(reference)),
        layers=layer_diffs,
        attention=attention_diffs,
    )
    COMPARISONS[name, device] = result
    return result


def report_table(limits: tuple[float, float, float]) -> list[str]:
    """A Markdown table of all comparisons made so far."""
    if not COMPARISONS:
        return []
    layer_limit, relative_limit, attention_limit = limits
    lines = [
        "| fixture | modality | batch | seq_len | max_abs_diff_output | max_abs_diff_worst_layer "
        "| attention_max_abs_diff | device | result |",
        "|---|---|--:|--:|--:|--:|--:|---|---|",
    ]
    for (name, device), result in sorted(COMPARISONS.items(), key=lambda item: item[0][1]):
        case = CASES[name]
        layer, attention = max(result.layers.values()), max(result.attention.values())
        passed = (
            max(result.output, layer) < layer_limit
            and result.output_relative < relative_limit
            and attention < attention_limit
        )
        lines.append(
            f"| {name} | {case['modality']} | {case['batch_size']} | {case['sequence_length']} "
            f"| {result.output:.1e} | {layer:.1e} | {attention:.1e} | {device} "
            f"| {'pass' if passed else 'FAIL'} |"
        )
    return lines
