"""Masks, losses, the order of batches, and the auxiliary head."""

import numpy as np
import pytest
import tensorflow as tf
from hypothesis import given, settings
from hypothesis import strategies as st

from lorascope.training.objectives import AuxLinearHead, MaskedReconstruction, split_batches

pytestmark = pytest.mark.unit

RATIO = 0.35


def make(strategy="random", loss="mse", space="latent_space", block_tokens=4, ratio=RATIO):
    return MaskedReconstruction(ratio, strategy, loss, space, block_tokens)


def as_grid(indices, shape):
    """The mask of every window as (windows, spaces, times) booleans."""
    grid = np.zeros((shape[0], shape[1] * shape[2]), bool)
    grid[tuple(indices.T)] = True
    return grid.reshape(shape)


@settings(deadline=None)
@given(
    strategy=st.sampled_from(["random", "contiguous_blocks"]),
    ratio=st.floats(0.05, 0.95),
    windows=st.integers(1, 5),
    spaces=st.integers(2, 40),
    times=st.integers(1, 20),
    block_tokens=st.integers(1, 6),
    padded=st.integers(0, 10),
    seed=st.integers(0, 2**32 - 1),
)
def test_masks(strategy, ratio, windows, spaces, times, block_tokens, padded, seed):
    objective = make(strategy, block_tokens=block_tokens, ratio=ratio)
    x = np.random.default_rng(0).uniform(1, 2, (windows, spaces, times, 3)).astype(np.float32)
    valid = np.ones((windows, spaces), bool)
    valid[0, : min(padded, spaces - 2)] = False
    original = x.copy()
    masked, indices = objective.mask(x, np.random.default_rng(seed), valid)
    np.testing.assert_array_equal(x, original)
    assert masked.dtype == np.float32

    # The indices name exactly the patches that are now zero, each once.
    assert indices.shape[1] == 2
    assert len(np.unique(indices, axis=0)) == len(indices)
    grid = as_grid(indices, (windows, spaces, times))
    np.testing.assert_array_equal(masked, np.where(grid[..., None], 0, x))
    assert not grid[~valid].any()

    # The share is right to within half a block, except at the limits: one block at least,
    # and never everything.
    length = 1 if strategy == "random" else min(block_tokens, times)
    slots = valid.sum(axis=1) * (times // length)
    blocks = np.round(ratio * valid.sum(axis=1) * times / length)
    expected = np.minimum(np.maximum(blocks, 1), slots - 1) * length
    np.testing.assert_array_equal(grid.sum(axis=(1, 2)), expected)

    # Every run of masked patches is made of whole blocks.
    edges = np.diff(np.pad(grid, ((0, 0), (0, 0), (1, 1))).astype(int), axis=-1)
    runs = np.nonzero(edges == -1)[2] - np.nonzero(edges == 1)[2]
    assert (runs % length == 0).all() and (runs >= length).all()


def test_mask_ratio_of_a_known_input():
    x = np.ones((3, 32, 16, 100), np.float32)
    for strategy, count in (("random", 179), ("contiguous_blocks", 180)):  # 0.35 * 512 = 179.2
        _, indices = make(strategy).mask(x, np.random.default_rng(0))
        assert len(indices) == 3 * count
        assert np.bincount(indices[:, 0]).tolist() == [count] * 3
        assert abs(count / 512 - RATIO) < 0.005


def test_random_masks_are_not_blocks():
    x = np.ones((8, 32, 16, 1), np.float32)
    grid = as_grid(make("random").mask(x, np.random.default_rng(0))[1], (8, 32, 16))
    neighbours = np.mean(grid[..., 1:][grid[..., :-1]])
    assert abs(neighbours - RATIO) < 0.05  # as likely as anywhere else
    grid = as_grid(make("contiguous_blocks").mask(x, np.random.default_rng(0))[1], (8, 32, 16))
    assert np.mean(grid[..., 1:][grid[..., :-1]]) > 0.75


def test_masks_depend_only_on_the_generator():
    x = np.ones((2, 32, 16, 1), np.float32)
    first, same, other = (
        make().mask(x, np.random.default_rng(seed))[1].tolist() for seed in (0, 0, 1)
    )
    assert first == same != other


@pytest.mark.parametrize("loss", ["mse", "smooth_l1"])
def test_only_masked_tokens_count(loss):
    rng = np.random.default_rng(0)
    target, pred = rng.normal(0, 1.5, (2, 2, 6, 5)).astype(np.float32)
    indices = np.array([[0, 1], [0, 4], [1, 5]], np.int32)
    error = np.stack([pred[w, t] - target[w, t] for w, t in indices])
    size = np.abs(error)
    expected = error**2 if loss == "mse" else np.where(size < 1, 0.5 * size**2, size - 0.5)
    objective = make(loss=loss)
    actual = objective.compute_loss(tf.constant(target), tf.constant(pred), indices)
    assert float(actual) == pytest.approx(expected.mean(), rel=1e-6)
    pred[0, 0] += 100
    again = objective.compute_loss(tf.constant(target), tf.constant(pred), indices)
    assert float(again) == float(actual)


def test_the_readout_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    objective = make(space="input_space")
    with pytest.raises(RuntimeError, match="fit_readout"):
        objective.predict(tf.zeros((1, 1, 8)))
    tokens = rng.normal(2, 1, (500, 8)).astype(np.float32)
    patches = tokens @ rng.normal(0, 1, (8, 20)).astype(np.float32) + 3
    objective.fit_readout(tokens, patches, ridge=1e-9)
    np.testing.assert_allclose(objective.predict(tf.constant(tokens)), patches, atol=1e-4)


def test_batches_are_reproducible_and_can_be_skipped():
    dataset = tf.data.Dataset.range(10)

    def take(count, seed=0, start=0):
        batches = split_batches(dataset, 3, np.random.default_rng(seed), start)
        return [next(batches).numpy().tolist() for _ in range(count)]

    batches = take(9)
    assert take(9) == batches
    assert take(9, seed=1) != batches
    for start in range(9):
        assert take(9 - start, start=start) == batches[start:]
    epochs = [np.concatenate(batches[i : i + 3]).tolist() for i in (0, 3, 6)]
    for epoch in epochs:
        assert len(set(epoch)) == 9  # no window twice, and the tenth is left out
    assert epochs[0] != epochs[1] != epochs[2]
    with pytest.raises(ValueError, match="not enough"):
        next(split_batches(dataset, 11, np.random.default_rng(0)))


def test_auxiliary_head_learns_without_touching_its_input():
    rng = np.random.default_rng(0)
    labels = tf.constant(rng.integers(0, 3, 90))
    centres = rng.normal(0, 1, (3, 8))
    tokens = centres[labels][:, None, :] + rng.normal(0, 0.3, (90, 5, 8))
    tokens = tf.constant(tokens.astype(np.float32))
    head = AuxLinearHead(8, 3, lr=0.1)
    assert head.scores(head.logits(tokens).numpy(), labels.numpy())["auc"] == 0.5
    with tf.GradientTape() as tape:
        tape.watch(tokens)
        output = head.logits(tokens)
    assert tape.gradient(output, tokens) is None
    for _ in range(50):
        head.train_step(tokens, labels)
    scores = head.scores(head.logits(tokens).numpy(), labels.numpy())
    assert scores["accuracy"] > 0.95 and scores["auc"] > 0.99
    # Padded tokens are zero and must not change the mean.
    padded = tf.concat([tokens, tf.zeros((90, 7, 8))], axis=1)
    np.testing.assert_allclose(head.logits(padded), head.logits(tokens), atol=1e-5)


def test_auxiliary_scores_with_a_missing_class():
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [4.0, 1.0, 1.0]])
    scores = AuxLinearHead.scores(logits, np.array([0, 1, 1]))
    assert scores == {"accuracy": pytest.approx(2 / 3), "auc": pytest.approx(0.5)}
    assert AuxLinearHead.scores(logits, np.array([0, 0, 0])) == {"accuracy": pytest.approx(2 / 3)}
