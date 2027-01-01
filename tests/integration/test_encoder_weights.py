"""The transfer of the PyTorch checkpoint into TensorFlow variables."""

import numpy as np
import pytest

from lorascope.encoder.weight_mapping import TRANSFORMS, weight_mapping
from lorascope.encoder.weights import load_config, variable_paths
from tests.parity_tools import MANIFEST, MODALITIES, get_encoder, require_weights

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("modality", MODALITIES)
def test_every_tensor_goes_to_one_variable(modality):
    encoder = get_encoder(modality, "CPU")
    mapping = weight_mapping(encoder.config)
    variables = variable_paths(encoder.model)
    with np.load(require_weights()) as file:
        others = tuple(f"tokenizers.{other}." for other in MODALITIES if other != modality)
        needed = {n for n in file.files if not n.startswith("__") and not n.startswith(others)}
        assert mapping.keys() == needed  # nothing left over, nothing made up
        paths = [target.path for target in mapping.values()]
        assert len(paths) == len(set(paths))  # no variable is written twice
        assert set(paths) == variables.keys()  # no variable is left unset
        for name, target in mapping.items():
            expected = TRANSFORMS[target.transform](file[name])
            np.testing.assert_array_equal(variables[target.path], expected, err_msg=name)


def test_the_modalities_cover_the_whole_checkpoint():
    path = require_weights()
    with np.load(path) as file:
        checkpoint = {name for name in file.files if not name.startswith("__")}
    mapped = set()
    for modality in MODALITIES:
        mapped |= weight_mapping(load_config(path, modality)).keys()
    assert mapped == checkpoint


def test_weights_and_fixtures_come_from_the_same_release():
    config = load_config(require_weights(), "eeg")
    assert config.model_name == MANIFEST["model_name"]
    assert config.model_revision == MANIFEST["model_revision"]
    assert config.reference_commit == MANIFEST["universal_brain_commit"]
