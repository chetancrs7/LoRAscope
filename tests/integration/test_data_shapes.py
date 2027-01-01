"""The tensors have the shape, type and conventions of the encoder's input layer."""

import functools
import json
from pathlib import Path

import mne
import numpy as np
import pytest
from scipy.spatial import cKDTree

from lorascope.data.config import SPLITS
from lorascope.data.manifest import array_header
from lorascope.encoder.input_layers import INVALID, InputConfig
from lorascope.encoder.weights import load_config
from tests import data_tools
from tests.parity_tools import require_weights

pytestmark = pytest.mark.integration


def input_config(name: str) -> InputConfig:
    return load_config(require_weights(), data_tools.config_of(name).modality).input


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_configuration_fits_the_input_layer(name):
    config, encoder = data_tools.config_of(name), input_config(name)
    assert config.sampling_rate == encoder.sample_rate
    # The encoder would fill up an incomplete time patch with zeros.
    assert config.window_samples % encoder.patch_samples == 0


@pytest.mark.parametrize(("name", "split"), data_tools.FILES)
def test_tensors_fit_the_input_layer(name, split):
    config, encoder = data_tools.config_of(name), input_config(name)
    path = data_tools.tensor_file(name, split)
    shape, dtype = array_header(path, "inputs")
    windows, channels, samples = shape
    assert dtype == np.float32
    assert windows > 0
    assert samples == config.window_samples
    assert channels % encoder.channels_per_patch == 0
    assert array_header(path, "channel_positions") == (
        (windows, channels, encoder.position_columns),
        np.dtype(np.float32),
    )
    for per_window in ("labels", "subject_ids", "recording_ids", "window_ids", "start_seconds"):
        assert array_header(path, per_window)[0] == (windows,)

    metadata = json.loads(str(data_tools.read_array(path, "metadata")))
    assert metadata == {
        "condition": name,
        "split": split,
        "modality": config.modality,
        "sampling_rate": config.sampling_rate,
        "window_len_sec": config.window_len_sec,
    }


@pytest.mark.parametrize(("name", "split"), data_tools.FILES)
def test_values_of_a_small_slice(name, split):
    config = data_tools.config_of(name)
    inputs = data_tools.batch(name, split, 8)
    x, positions = inputs["x"], inputs["channel_positions"]
    assert np.isfinite(x).all()
    assert np.isfinite(positions).all()
    assert np.abs(x).max() <= config.preprocessing.clip
    # Robust scaling gives every channel an interquartile range of 1 over its recording.
    padded = (positions == np.float32(INVALID)).all(axis=-1)
    assert not x[padded].any()
    spread = np.subtract(*np.percentile(x[~padded], [75, 25]))
    assert 0.3 < spread < 3
    # Sensors lie on or in the head: some centimetres from the origin, but not metres.
    scale = getattr(config.preprocessing, "position_scale", 1)
    distance = np.linalg.norm(positions[~padded][:, :3], axis=-1) / scale
    assert distance.min() > 0.005
    assert distance.max() < 0.2


@functools.cache
def scalp() -> tuple[cKDTree, np.ndarray]:
    """The points and outward normals of the average head, in MNI305 and metres."""
    path = Path(mne.__file__).parent / "data/fsaverage/fsaverage-head.fif"
    surface = mne.read_bem_surfaces(path, verbose="ERROR")[0]
    return cKDTree(surface["rr"]), surface["nn"]


@pytest.mark.parametrize(("name", "split"), data_tools.FILES)
def test_sensors_are_where_their_modality_puts_them(name, split):
    """On the scalp, around it, or inside it. A wrong frame or unit would show here."""
    config = data_tools.config_of(name)
    positions = data_tools.read_array(data_tools.tensor_file(name, split), "channel_positions")
    rows = np.unique(positions.reshape(-1, positions.shape[-1]), axis=0)
    xyz = rows[(rows != np.float32(INVALID)).any(axis=-1), :3]
    xyz = xyz / getattr(config.preprocessing, "position_scale", 1)
    tree, normals = scalp()
    distance, nearest = tree.query(xyz)
    height = distance * np.sign(((xyz - tree.data[nearest]) * normals[nearest]).sum(axis=-1))
    low, middle, high = np.percentile(height, [5, 50, 95])
    if config.modality in ("eeg", "fnirs"):
        assert abs(middle) < 0.01
        assert low > -0.02 and high < 0.02
    elif config.modality == "meg":  # in a helmet
        assert low > 0 and high < 0.08
    else:  # in each person's own space, so the average head fits only roughly
        assert low > -0.08 and high < 0


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_all_splits_have_one_input_shape(name):
    files = [data_tools.tensor_file(name, split) for split in SPLITS]
    shapes = {array_header(file, "inputs")[0][1:] for file in files}
    assert shapes == {data_tools.described(name).encoder_input_shape[1:]}
