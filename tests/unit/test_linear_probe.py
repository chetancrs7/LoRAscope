"""Linear probes on made-up activations with known answers."""

import warnings

import numpy as np
import pytest

from lorascope.probes.linear_probe import LinearProbe, probe_all_layers

pytestmark = pytest.mark.unit

WINDOWS, SPACES, TIMES, DIM = 120, 4, 3, 10


@pytest.fixture(scope="module")
def data():
    """Layers whose tokens tell the label in different ways."""
    rng = np.random.default_rng(0)
    labels = rng.permutation(np.repeat([0, 1, 2], WINDOWS // 3))
    noise = rng.normal(size=(WINDOWS, SPACES * TIMES, DIM)).astype(np.float32) + 5
    centres = 4 * rng.normal(size=(3, DIM)).astype(np.float32)
    everywhere = noise + centres[labels][:, None]
    last = noise.copy()
    last[:, TIMES - 1 :: TIMES] += centres[labels][:, None]
    # In the other time patches, it is cancelled out, so that the mean says nothing.
    last[:, 0::TIMES] -= centres[labels][:, None]
    return {"noise": noise, "last": last, "everywhere": everywhere}, labels


def test_separable_and_random_labels(data):
    layers, labels = data
    x = layers["everywhere"].mean(axis=1)
    probe = LinearProbe().fit(x[:80], labels[:80])
    assert probe.score(x[80:], labels[80:]) == 1
    assert probe.cross_validate(x, labels, 3) == 1
    scores = [
        LinearProbe().cross_validate(x, np.random.default_rng(seed).permutation(labels), 3)
        for seed in range(20)
    ]
    assert np.mean(scores) == pytest.approx(1 / 3, abs=0.04)


def test_settings_reach_the_model(data):
    layers, labels = data
    x = layers["everywhere"].mean(axis=1) * np.logspace(-3, 3, DIM)
    sizes = {
        C: np.abs(LinearProbe(C=C, max_iter=2000).fit(x, labels).model[-1].coef_).sum()
        for C in (1e-3, 1.0)
    }
    assert sizes[1e-3] < 0.2 * sizes[1.0]  # a smaller C is a stronger regularization
    assert len(LinearProbe().model) == 2 and len(LinearProbe(standardize=False).model) == 1
    np.testing.assert_allclose(
        LinearProbe().fit(x, labels).model[0].transform(x).std(axis=0), 1, rtol=1e-6
    )


def test_all_layers(data):
    layers, labels = data
    result = probe_all_layers(layers, labels, list(layers), pooling="mean")
    assert set(result) == {"per_layer", "best_layer", "chance", "probes", "skipped"}
    assert list(result["per_layer"]) == list(layers)
    assert result["best_layer"] == "everywhere" and not result["skipped"]
    assert result["per_layer"]["everywhere"] == 1
    assert result["per_layer"]["noise"] < 0.55 and result["per_layer"]["last"] < 0.55
    assert result["chance"] == pytest.approx(1 / 3)
    fitted = result["probes"]["everywhere"]
    assert fitted.score(layers["everywhere"].mean(axis=1), labels) == 1

    last = probe_all_layers(layers, labels, ["noise", "last"], pooling="last", times=TIMES)
    assert last["best_layer"] == "last" and last["per_layer"]["last"] == 1
    with pytest.raises(ValueError, match="time patches"):
        probe_all_layers(layers, labels, ["last"], pooling="last")

    pooled = {name: values.mean(axis=1) for name, values in layers.items()}
    again = probe_all_layers(pooled, labels, list(layers))
    assert again["per_layer"] == result["per_layer"]


@pytest.mark.parametrize(
    ("labels", "reason"),
    [
        (None, "no labels"),
        (np.zeros(WINDOWS, int), "2 labels"),
        (np.r_[np.zeros(WINDOWS - 2, int), 1, 1], "3 windows"),
    ],
)
def test_skipped(data, labels, reason):
    result = probe_all_layers(data[0], labels, ["noise"])
    assert result["per_layer"] == {} and result["skipped"] is True
    assert reason in result["reason"]


def test_padded_tokens_do_not_count(data):
    layers, labels = data
    padded = np.concatenate([layers["everywhere"], np.zeros((WINDOWS, 50, DIM))], axis=1)
    results = [
        probe_all_layers({"a": values}, labels, ["a"])["probes"]["a"].model[-1].coef_
        for values in (layers["everywhere"], padded.astype(np.float32))
    ]
    np.testing.assert_allclose(*results, rtol=1e-3)


def test_no_warnings(data):
    layers, labels = data
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        probe_all_layers(layers, labels, list(layers))
