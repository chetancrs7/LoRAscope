"""The Procrustes distance against known cases and against SciPy and NumPy."""

import numpy as np
import pytest
import tensorflow as tf
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.linalg import orthogonal_procrustes

from lorascope.probes.cka import center
from lorascope.probes.procrustes import (
    best_rotation,
    procrustes_distance,
    procrustes_per_layer,
    spread,
)

pytestmark = pytest.mark.unit


def random(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape)


def orthogonal(seed, size):
    return np.linalg.qr(random(seed, size, size))[0]


def reference_distance(x, y):
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    rotation, _ = orthogonal_procrustes(x, y)
    return np.linalg.norm(x @ rotation - y) / np.sqrt(len(x))


def test_known_cases():
    x = random(0, 100, 6) * np.linspace(0.1, 5, 6)
    assert float(procrustes_distance(x, x)) == pytest.approx(0, abs=1e-12)
    rotated = x @ orthogonal(1, 6) + 5
    assert float(procrustes_distance(x, rotated)) == pytest.approx(0, abs=1e-12)
    # Scaling by 1.5 moves every example by half its distance from the mean.
    assert float(procrustes_distance(x, 1.5 * x)) == pytest.approx(0.5 * float(spread(x)))
    # A shift of one column, by +1 for one half of the examples and -1 for the other
    halves = np.repeat([[1.0], [-1.0]], 50, axis=0)
    line = np.linspace(-1, 1, 100)[:, None] * 100
    apart = np.hstack([line, 0 * halves]), np.hstack([line, halves])
    assert 0 < float(procrustes_distance(*apart)) <= 1


@settings(max_examples=30, deadline=None)
@given(n=st.integers(2, 40), d=st.integers(1, 12), seed=st.integers(0, 99))
def test_matches_the_reference(n, d, seed):
    x, y = random(seed, n, d), random(seed + 1000, n, d)
    expected = reference_distance(x, y)
    assert float(procrustes_distance(x, y)) == pytest.approx(expected, abs=1e-9)
    assert float(procrustes_distance(y, x)) == pytest.approx(expected, abs=1e-9)
    low = procrustes_distance(tf.constant(x, tf.float32), tf.constant(y, tf.float32))
    assert float(low) == pytest.approx(expected, abs=1e-5)


def test_the_rotation_is_the_best_and_has_no_ambiguous_signs():
    x, y = (center(random(seed, 50, 5)).numpy() for seed in (0, 1))
    rotation = best_rotation(x, y).numpy()
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(5), atol=1e-12)
    best = np.linalg.norm(x @ rotation - y)
    for seed in range(20):
        assert np.linalg.norm(x @ orthogonal(seed, 5) - y) > best
    u, _, vt = np.linalg.svd(x.T @ y)
    signs = np.diag([1, -1, 1, -1, -1])
    np.testing.assert_allclose((u @ signs) @ (signs @ vt), rotation, atol=1e-10)
    np.testing.assert_array_equal(best_rotation(x, y), rotation)


def test_representations_of_low_rank():
    """Then some singular vectors are arbitrary, but the distance does not depend on them."""
    x = random(0, 50, 2) @ random(1, 2, 8)
    assert float(procrustes_distance(x, x @ orthogonal(2, 8))) == pytest.approx(0, abs=1e-6)
    constant = np.ones((50, 8))
    assert float(procrustes_distance(constant, constant)) == 0


def test_per_layer():
    a = {"first": random(0, 30, 4), "only_a": random(1, 30, 4), "last": random(2, 30, 4)}
    b = {"last": random(3, 30, 4), "first": a["first"]}
    result = procrustes_per_layer(a, b)
    assert list(result) == ["first", "last"]
    assert float(result["first"]) == pytest.approx(0, abs=1e-12)
    assert float(result["last"]) == pytest.approx(reference_distance(a["last"], b["last"]))
