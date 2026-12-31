"""Numerical parity between the TensorFlow encoder and the PyTorch reference.

The golden values come from the reference in float32 on the CPU. ``make parity`` runs these
tests and prints the measured differences.
"""

import numpy as np
import pytest

from tests.parity_tools import (
    CASES,
    DEVICES,
    FIXTURES,
    MANIFEST,
    MODALITIES,
    REFS,
    compare,
    load_inputs,
    max_abs_diff,
    run,
)

pytestmark = [pytest.mark.unit, pytest.mark.parity]

# Agreed limits. No test relaxes them.
ABSOLUTE = 1e-4
RELATIVE = 1e-4
ATTENTION = 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_output_matches_reference(name, device):
    result = compare(name, device)
    assert result.output < ABSOLUTE
    assert result.output_relative < RELATIVE


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_every_layer_matches_reference(name, device):
    layers = compare(name, device).layers
    blocks = {f"block_{i}/{part}" for i in range(6) for part in ("attention", "mlp")}
    assert layers.keys() == blocks | {"input_projection", "embeddings"}
    assert {layer: diff for layer, diff in layers.items() if not diff < ABSOLUTE} == {}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_attention_matches_reference(name, device):
    attention = compare(name, device).attention
    assert attention.keys() == {f"block_{i}" for i in range(6)}
    assert {block: diff for block, diff in attention.items() if not diff < ATTENTION} == {}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("modality", MODALITIES)
def test_repeated_runs_are_identical(modality, device):
    inputs = load_inputs(f"{modality}_b2_medium")
    first, second = (run(modality, inputs, device) for _ in range(2))
    np.testing.assert_array_equal(first[0], second[0])
    for a, b in zip(first[1:], second[1:], strict=True):
        assert a.keys() == b.keys()
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.parametrize("device", DEVICES)
def test_matches_phase_1_smoke_output(device):
    path = REFS / "smoke" / "golden_smoke.npz"
    if not path.exists():
        pytest.skip(f"no Phase 1 smoke output at {path}")
    with np.load(path) as smoke:
        inputs = {key: smoke[key] for key in ("x", "channel_positions")}
        float32, bfloat16 = smoke["output_cpu_fp32"], smoke["output"]
    output = run("eeg", inputs, device)[0]
    assert max_abs_diff(output, float32) < ABSOLUTE
    # The file's main output ran on CUDA, where the reference computes attention in
    # bfloat16. That alone moves it further from the reference's own float32 output than
    # the limit allows, so the port can only be as close to it as float32 PyTorch is.
    assert max_abs_diff(output, bfloat16) < max_abs_diff(float32, bfloat16) + ABSOLUTE


def test_fixtures_match_their_manifest():
    assert {path.name for path in FIXTURES.glob("*.npz")} == {c["file"] for c in CASES.values()}
    sizes = {name: (FIXTURES / case["file"]).stat().st_size for name, case in CASES.items()}
    assert sizes == {name: case["size_bytes"] for name, case in CASES.items()}
    assert sum(sizes.values()) < 50e6
    assert len(MANIFEST["universal_brain_commit"]) == len(MANIFEST["model_revision"]) == 40
    for name, case in CASES.items():
        shape = load_inputs(name)["x"].shape
        assert shape == (case["batch_size"], case["channels"], case["sequence_length"])
    for modality in MODALITIES:
        cases = [case for case in CASES.values() if case["modality"] == modality]
        assert {case["batch_size"] for case in cases} >= {1, 2, 4}
        assert len({case["sequence_length"] for case in cases}) >= 3
