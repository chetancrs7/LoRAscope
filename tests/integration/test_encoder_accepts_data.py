"""The Phase 3 encoder accepts a batch of every condition."""

import numpy as np
import pytest
import tensorflow as tf

from lorascope.encoder.input_layers import INVALID
from tests import data_tools
from tests.parity_tools import get_encoder

pytestmark = [pytest.mark.integration, pytest.mark.gpu]

BATCH = 4


@pytest.mark.parametrize(("name", "split"), data_tools.FILES)
def test_encoder_accepts_a_batch(name, split):
    inputs = data_tools.batch(name, split, BATCH)
    encoder = get_encoder(data_tools.config_of(name).modality, "GPU")
    settings = encoder.config.input
    with tf.device("GPU"):
        output = encoder(inputs)
    assert output.device.endswith("GPU:0")
    output = output.numpy()

    batch, channels, samples = inputs["x"].shape
    spaces = channels // settings.channels_per_patch
    times = samples // settings.patch_samples
    assert output.shape == (batch, spaces * times, encoder.config.dim)
    assert output.dtype == np.float32
    assert np.isfinite(output).all()

    # Padded channels, and only those, have empty tokens.
    padded = (inputs["channel_positions"] == np.float32(INVALID)).all(axis=-1)
    padded = np.repeat(padded[:, :: settings.channels_per_patch], times, axis=1)
    np.testing.assert_array_equal(~output.any(axis=-1), padded)
    # Different windows give different outputs.
    assert np.abs(output[0] - output[1]).max() > 1e-3
