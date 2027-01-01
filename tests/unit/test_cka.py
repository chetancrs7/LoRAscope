"""CKA against known cases and against a separate implementation in NumPy."""

import numpy as np
import pytest
import tensorflow as tf
from hypothesis import given, settings
from hypothesis import strategies as st

from lorascope.probes.cka import cka_matrix, linear_cka, rbf_cka

pytestmark = pytest.mark.unit

# float32 sums over a few hundred rows. In float64 the results agree to 1e-10.
FLOAT32_TOLERANCE = 2e-5


def random(seed, *shape):
    return np.random.default_rng(seed).normal(size=shape)


def orthogonal(seed, size):
    return np.linalg.qr(random(seed, size, size))[0]


def reference_cka(x, y, kernel):
    """The definition with n x n kernels and an explicit centering matrix."""

    def gram(values):
        if kernel == "linear":
            return values @ values.T
        distances = np.linalg.norm(values[:, None] - values[None], axis=-1)
        width = np.median(distances[np.triu_indices(len(values), 1)])
        return np.exp(-(distances**2) / (2 * width**2))

    h = np.eye(len(x)) - 1 / len(x)
    k, m = (h @ gram(values) @ h for values in (x, y))
    return np.trace(k @ m) / np.sqrt(np.trace(k @ k) * np.trace(m @ m))


@pytest.mark.parametrize("cka", [linear_cka, rbf_cka])
def test_known_cases(cka):
    x = random(0, 200, 8) * np.linspace(0.1, 5, 8) + 3
    assert float(cka(x, x)) == pytest.approx(1, abs=1e-10)
    assert float(cka(x, x @ orthogonal(1, 8))) == pytest.approx(1, abs=1e-10)
    assert float(cka(x, 7 * x - 100)) == pytest.approx(1, abs=1e-10)
    assert float(cka(x, np.ones((200, 3)))) == 0
    changed = float(cka(x, x + random(2, 200, 8)))
    assert 0.1 < changed < 0.99


@settings(max_examples=30, deadline=None)
@given(n=st.integers(3, 40), d1=st.integers(1, 12), d2=st.integers(1, 12), seed=st.integers(0, 99))
def test_matches_the_reference(n, d1, d2, seed):
    x, y = random(seed, n, d1), random(seed + 1000, n, d2) + 2
    y[:, 0] += x[:, 0]
    for cka, kernel in ((linear_cka, "linear"), (rbf_cka, "rbf")):
        expected = reference_cka(x, y, kernel)
        assert float(cka(x, y)) == pytest.approx(expected, abs=1e-9)
        low = cka(tf.constant(x, tf.float32), tf.constant(y, tf.float32))
        assert float(low) == pytest.approx(expected, abs=FLOAT32_TOLERANCE)


def test_unrelated_representations():
    """Not exactly 0: the docs give d / (n + d) as the level to expect."""
    n, d = 4000, 40
    value = float(linear_cka(random(0, n, d), random(1, n, d)))
    assert value == pytest.approx(d / (n + d), rel=0.1)
    assert value < 0.011
    few = float(linear_cka(random(0, 40, 40), random(1, 40, 40)))
    assert few == pytest.approx(0.5, abs=0.05)  # far too few examples


def test_large_values_do_not_overflow():
    x = tf.constant(random(0, 100, 5) * 1e15, tf.float32)
    assert float(linear_cka(x, x)) == pytest.approx(1, abs=FLOAT32_TOLERANCE)


def test_sigma_is_relative_to_the_distances():
    x, y = random(0, 50, 4), random(0, 50, 4) + random(1, 50, 4)
    assert float(rbf_cka(x, y, 0.5)) == pytest.approx(float(rbf_cka(1e3 * x, y, 0.5)), abs=1e-9)
    assert abs(float(rbf_cka(x, y, 0.5)) - float(rbf_cka(x, y, 2.0))) > 0.01


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_matrix(kernel):
    a = {"first": random(0, 60, 5), "only_a": random(1, 60, 5), "last": random(2, 60, 3)}
    b = {"last": a["last"] + random(3, 60, 3), "first": a["first"] @ orthogonal(4, 5)}
    result = cka_matrix(a, b, kernel)
    assert result["layer_order"] == ["first", "last"]
    matrix = result["matrix"].numpy()
    assert matrix.shape == (2, 2)
    for i, one in enumerate(result["layer_order"]):
        assert float(result["per_layer"][one]) == matrix[i, i]
        for j, two in enumerate(result["layer_order"]):
            assert matrix[i, j] == pytest.approx(reference_cka(a[one], b[two], kernel), abs=1e-9)
    assert matrix[0, 0] == pytest.approx(1, abs=1e-10)

    same = cka_matrix(a, a, kernel)["matrix"].numpy()
    assert same.shape == (3, 3)
    np.testing.assert_allclose(same, same.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(same), 1, atol=1e-10)
    swapped = cka_matrix(b, a, kernel)
    order = [swapped["layer_order"].index(name) for name in result["layer_order"]]
    np.testing.assert_allclose(swapped["matrix"].numpy()[order][:, order], matrix.T, atol=1e-12)
    with pytest.raises(ValueError, match="no layer in common"):
        cka_matrix(a, {"other": a["first"]}, kernel)
