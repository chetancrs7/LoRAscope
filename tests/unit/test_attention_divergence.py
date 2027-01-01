"""The Jensen-Shannon divergence against known cases and against SciPy."""

import numpy as np
import pytest
import tensorflow as tf
from scipy.spatial.distance import jensenshannon

from lorascope.probes.attention_divergence import (
    attention_divergence_per_layer,
    jensen_shannon_divergence,
)

pytestmark = pytest.mark.unit

BATCH, HEADS, TOKENS = 3, 2, 7


def attention(seed, sharpness=1.0, dtype=np.float64):
    """Random maps of shape (batch, heads, tokens, tokens) whose rows sum to 1."""
    scores = np.random.default_rng(seed).normal(size=(BATCH, HEADS, TOKENS, TOKENS)) * sharpness
    weights = np.exp(scores)
    return (weights / weights.sum(axis=-1, keepdims=True)).astype(dtype)


def test_known_cases():
    p = attention(0)
    assert np.all(jensen_shannon_divergence(p, p).numpy() == 0)
    left, right = np.eye(4), np.roll(np.eye(4), 1, axis=0)
    for dtype in (np.float32, np.float64):
        apart = jensen_shannon_divergence(left.astype(dtype), right.astype(dtype)).numpy()
        np.testing.assert_allclose(apart, np.log(2), rtol=1e-6)
    # Half of the weight moves away: worked out by hand from the definition
    p, q = np.array([1.0, 0.0]), np.array([0.5, 0.5])
    expected = (np.log(1 / 0.75) + 0.5 * np.log(0.5 / 0.75) + 0.5 * np.log(0.5 / 0.25)) / 2
    assert float(jensen_shannon_divergence(p, q)) == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("sharpness", [0.1, 1, 10, 200])
def test_matches_scipy(sharpness):
    """With a sharpness of 200, most probabilities are zero or close to it."""
    p, q = attention(0, sharpness), attention(1, sharpness)
    expected = jensenshannon(p, q, axis=-1) ** 2  # SciPy returns the square root
    np.testing.assert_allclose(jensen_shannon_divergence(p, q), expected, atol=1e-10)
    low = jensen_shannon_divergence(p.astype(np.float32), q.astype(np.float32))
    np.testing.assert_allclose(low, expected, atol=1e-6)
    np.testing.assert_allclose(jensen_shannon_divergence(q, p), expected, atol=1e-10)
    turned = jensen_shannon_divergence(np.swapaxes(p, 1, 3), np.swapaxes(q, 1, 3), axis=1)
    np.testing.assert_allclose(np.swapaxes(turned, 1, 2), expected, atol=1e-10)


def test_small_changes_keep_their_digits_in_float32():
    """An adapter that has just begun to train changes little. Written in the usual way, with
    log(P / M), float32 would give only noise here."""
    p = attention(0)
    q = p * (1 + 1e-3 * np.random.default_rng(1).normal(size=p.shape))
    q /= q.sum(axis=-1, keepdims=True)
    low_p, low_q = p.astype(np.float32), q.astype(np.float32)
    expected = jensen_shannon_divergence(low_p.astype(np.float64), low_q.astype(np.float64))
    assert expected.numpy().max() < 1e-6
    np.testing.assert_allclose(jensen_shannon_divergence(low_p, low_q), expected, rtol=1e-2)


def test_reductions():
    base = {"block_0": attention(0), "block_1": attention(1), "only_base": attention(2)}
    adapted = {"block_1": attention(3), "block_0": attention(0)}
    rows = jensenshannon(base["block_1"], adapted["block_1"], axis=-1) ** 2
    assert rows.shape == (BATCH, HEADS, TOKENS)

    mean = attention_divergence_per_layer(base, adapted)
    heads = attention_divergence_per_layer(base, adapted, reduce="per_head")
    for result in (mean, heads):
        assert list(result["per_layer"]) == list(result["per_head"]) == ["block_0", "block_1"]
        assert result["per_head"]["block_1"].shape == (HEADS,)
        np.testing.assert_allclose(
            result["per_head"]["block_1"], rows.mean(axis=(0, 2)), atol=1e-10
        )
        assert np.all(result["per_layer"]["block_0"].numpy() == 0)
    assert mean["per_layer"]["block_1"].shape == ()
    assert float(mean["per_layer"]["block_1"]) == pytest.approx(rows.mean(), abs=1e-10)
    np.testing.assert_array_equal(heads["per_layer"]["block_1"], heads["per_head"]["block_1"])


def test_rows_of_invalid_tokens_do_not_count():
    p, q = attention(0), attention(1)
    expected = jensenshannon(p[:, :, :4], q[:, :, :4], axis=-1) ** 2
    p[:, :, 4:], q[:, :, 4:] = 0, 0
    result = attention_divergence_per_layer({"a": tf.constant(p)}, {"a": tf.constant(q)})
    assert float(result["per_layer"]["a"]) == pytest.approx(expected.mean(), abs=1e-10)
