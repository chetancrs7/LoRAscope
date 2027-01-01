"""The golden fixtures of the PyTorch reference are complete. They hold no weights."""

import pytest

from tests.parity_tools import CASES, FIXTURES, MANIFEST, MODALITIES, load_inputs

pytestmark = pytest.mark.unit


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
