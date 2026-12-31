"""What must hold for every LoRA layer, whatever its size, rank and settings.

The layer tests are property-based: Hypothesis searches the settings for a counterexample.
The injection tests use small encoders with random weights.
"""

import tempfile

import numpy as np
import pytest
import tensorflow as tf
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from lorascope.encoder import Encoder
from lorascope.lora import (
    LoRAAdapter,
    LoRAConfig,
    LoRALinear,
    count_trainable_params,
    inject_lora,
    list_targets,
    lora_layers,
    wrap,
)
from tests.small_encoder import DEPTH, DIM, INPUTS, make_inputs, write_checkpoint

pytestmark = pytest.mark.unit

ATTENTION = ["wq", "wk", "wv", "wo"]
SEEDS = st.integers(0, 2**32 - 1)
SIZES = st.integers(8, 256)

# The first call of a TensorFlow operation is slow, so a time limit per example would fail.
settings.register_profile("lora", deadline=None, max_examples=100)
settings.load_profile("lora")


@pytest.fixture(scope="module", autouse=True)
def full_precision():
    """What creating an ``Encoder`` does. Otherwise TensorFlow multiplies matrices with about
    three digits on recent GPUs (TF32), and the layer tests create no encoder."""
    tf.config.experimental.enable_tensor_float_32_execution(False)


def make_config(**values):
    return LoRAConfig(**{"target_modules": ATTENTION, **values})


def make_dense(rng, in_features, out_features, use_bias=True):
    """A layer with random weights, whose size is that of the encoder's weights."""
    dense = tf.keras.layers.Dense(out_features, use_bias=use_bias, name="dense")
    dense.build((None, in_features))
    for variable in dense.weights:
        variable.assign(rng.normal(0, 0.1, variable.shape))
    return dense


def fill(rng, layer):
    """Give A and B random values, as if the layer had been trained."""
    for matrix in (layer.A, layer.B):
        matrix.assign(rng.normal(0, 0.1, matrix.shape))


def make_x(rng, *shape):
    return tf.constant(rng.standard_normal(shape, np.float32))


# The layer ---------------------------------------------------------------------------------


@given(
    rank=st.integers(1, 64),
    alpha=st.floats(1.0, 128.0, allow_nan=False),
    in_features=SIZES,
    out_features=SIZES,
    batch=st.integers(1, 8),
    seq_len=st.integers(1, 32),
    use_bias=st.booleans(),
    seed=SEEDS,
)
def test_zero_init_matches_base(
    rank, alpha, in_features, out_features, batch, seq_len, use_bias, seed
):
    rng = np.random.default_rng(seed)
    base = make_dense(rng, in_features, out_features, use_bias)
    x = make_x(rng, batch, seq_len, in_features)
    before = base(x).numpy()
    lora = LoRALinear(base, make_config(rank=rank, alpha=alpha))
    assert np.any(lora.A.numpy())  # or no gradient would ever reach B
    np.testing.assert_allclose(lora(x).numpy(), before, atol=1e-7, rtol=0)
    # Stricter than the tolerance above: adding zeros must not change a single bit.
    np.testing.assert_array_equal(lora(x).numpy(), before)


@given(rank=st.integers(1, 64), use_bias=st.booleans(), dropout=st.sampled_from([0.0, 0.1]))
def test_only_a_and_b_trainable(rank, use_bias, dropout):
    base = make_dense(np.random.default_rng(0), 16, 24, use_bias)
    lora = LoRALinear(base, make_config(rank=rank, dropout=dropout))
    for value in (True, False, True):  # the base layer must survive being switched on
        lora.trainable = value
        assert [v.name for v in lora.trainable_variables] == (["A", "B"] if value else [])
        assert base.trainable_variables == []
        assert not any(variable.trainable for variable in base.variables)


@given(rank=st.integers(1, 32), alpha=st.floats(1, 64))
def test_scaling_formula(rank, alpha):
    lora = LoRALinear(tf.keras.layers.Dense(4), make_config(rank=rank, alpha=alpha))
    assert abs(lora.scaling - alpha / rank) < 1e-9


@given(rank=st.integers(1, 32), alpha=st.floats(1, 64))
def test_rslora_scaling(rank, alpha):
    config = make_config(rank=rank, alpha=alpha, use_rslora=True)
    lora = LoRALinear(tf.keras.layers.Dense(4), config)
    assert abs(lora.scaling - alpha / rank**0.5) < 1e-9


@given(
    rank=st.integers(1, 64),
    alpha=st.floats(1.0, 128.0),
    use_rslora=st.booleans(),
    in_features=SIZES,
    out_features=SIZES,
    seed=SEEDS,
)
def test_save_load_roundtrip(rank, alpha, use_rslora, in_features, out_features, seed):
    rng = np.random.default_rng(seed)
    config = make_config(rank=rank, alpha=alpha, use_rslora=use_rslora)
    base = make_dense(rng, in_features, out_features)
    trained = LoRALinear(base, config)
    fill(rng, trained)
    adapter = make_adapter(config, {"block_0/attention/wq": trained.get_lora_weights()})
    with tempfile.TemporaryDirectory() as folder:
        adapter.save(folder)
        loaded = LoRAAdapter.load(folder)
    assert loaded.config == config
    fresh = LoRALinear(base, loaded.config)
    fresh.set_lora_weights(loaded.weights["block_0/attention/wq"])
    x = make_x(rng, 4, in_features)
    np.testing.assert_array_equal(fresh(x), trained(x))


@given(
    rank=st.integers(1, 64),
    alpha=st.floats(1.0, 128.0),
    in_features=SIZES,
    out_features=SIZES,
    seed=SEEDS,
)
def test_delta_weight_shape(rank, alpha, in_features, out_features, seed):
    rng = np.random.default_rng(seed)
    lora = LoRALinear(
        make_dense(rng, in_features, out_features), make_config(rank=rank, alpha=alpha)
    )
    assert not np.any(lora.lora_delta())
    fill(rng, lora)
    delta = lora.lora_delta().numpy()
    assert delta.shape == (in_features, out_features)
    a, b = lora.A.numpy().astype(np.float64), lora.B.numpy().astype(np.float64)
    expected = a @ b * alpha / rank
    # Float32 rounds each of the rank products and sums: allow for the largest possible sum.
    limit = 1e-6 * np.abs(a).max() * np.abs(b).max() * rank * alpha / rank
    np.testing.assert_allclose(delta, expected, atol=limit, rtol=0)


@given(
    rank=st.integers(1, 16),
    alpha=st.floats(1.0, 64.0),
    in_features=st.integers(8, 64),
    out_features=st.integers(8, 64),
    seed=SEEDS,
)
def test_the_delta_is_what_the_layer_adds(rank, alpha, in_features, out_features, seed):
    """Adding ``lora_delta()`` to the kernel must give the layer's output."""
    rng = np.random.default_rng(seed)
    base = make_dense(rng, in_features, out_features)
    lora = LoRALinear(base, make_config(rank=rank, alpha=alpha))
    fill(rng, lora)
    x = make_x(rng, 4, in_features)
    actual = lora(x).numpy()
    base.kernel.assign_add(lora.lora_delta())
    merged = base(x).numpy()
    assert np.linalg.norm(actual - merged) < 1e-5 * np.linalg.norm(merged)


@pytest.mark.parametrize("init", ["kaiming_uniform", "normal", "xavier_uniform"])
def test_initial_a_has_the_documented_spread(init):
    base = make_dense(np.random.default_rng(0), 400, 300)
    a = LoRALinear(base, make_config(rank=50, init_a=init)).A.numpy()
    if init == "normal":
        assert a.std() == pytest.approx(1 / 50, rel=0.05)
        return
    limit = np.sqrt(1 / 400) if init == "kaiming_uniform" else np.sqrt(6 / (400 + 50))
    assert 0.98 * limit < np.abs(a).max() <= limit
    assert a.std() == pytest.approx(limit / np.sqrt(3), rel=0.05)


def test_gradients_reach_a_and_b():
    rng = np.random.default_rng(0)
    lora = LoRALinear(make_dense(rng, 16, 24), make_config(rank=4))
    x = make_x(rng, 8, 16)

    def gradients():
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(lora(x) ** 2)
        # Not tape.watched_variables(): TensorFlow does not know what Keras has frozen.
        return tape.gradient(loss, [v.value for v in lora.trainable_variables])

    a, b = gradients()
    assert not np.any(a)  # the gradient of A is a product with B, which is still zero
    assert np.abs(b).min() > 0
    lora.B.assign_sub(1e-3 * b)
    a, _ = gradients()
    assert np.abs(a).min() > 0


def test_dropout_acts_on_the_lora_path_in_training_only():
    rng = np.random.default_rng(0)
    base = make_dense(rng, 64, 32)
    lora = LoRALinear(base, make_config(rank=4, dropout=0.5))
    plain = LoRALinear(base, make_config(rank=4))
    x = make_x(rng, 2000, 64)
    # With B at zero, only dropout on the base path could show.
    np.testing.assert_array_equal(lora(x, training=True), base(x))
    fill(rng, lora)
    plain.set_lora_weights(lora.get_lora_weights())
    for training in (None, False):
        np.testing.assert_array_equal(lora(x, training=training), plain(x))
    np.testing.assert_array_equal(plain(x, training=True), plain(x))
    # Each call drops other inputs, and scales the rest so that the mean stays the same.
    update = (plain(x) - base(x)).numpy()
    first, second = ((lora(x, training=True) - base(x)).numpy() for _ in range(2))
    assert np.abs(first - second).max() > 0.1 * update.std()
    slope = np.sum(first * update) / np.sum(update**2)
    assert slope == pytest.approx(1, abs=0.05)


def test_unfit_layers_and_weights_are_rejected():
    rng = np.random.default_rng(0)
    base = make_dense(rng, 16, 24)
    lora = wrap(base, make_config(rank=4))
    assert isinstance(lora, LoRALinear)
    with pytest.raises(RuntimeError, match="already is a LoRA layer"):
        wrap(lora, make_config())
    with pytest.raises(TypeError, match="wraps Dense layers"):
        wrap(tf.keras.layers.Conv1D(4, 3), make_config())
    with pytest.raises(ValueError, match="activation"):
        wrap(tf.keras.layers.Dense(4, activation="relu"), make_config())
    weights = lora.get_lora_weights()
    with pytest.raises(ValueError, match="do not fit"):
        lora.set_lora_weights({**weights, "A": weights["A"].T})
    with pytest.raises(ValueError, match="scaling"):
        lora.set_lora_weights({**weights, "scaling": 1.0})


@pytest.mark.parametrize(
    "values",
    [
        {"rank": 0},
        {"alpha": 0.0},
        {"alpha": float("inf")},
        {"dropout": -0.1},
        {"dropout": 0.6},
        {"target_modules": []},
        {"target_modules": ["wq", "wq"]},
        {"init_a": "zeros"},
        {"init_a": "ones"},
        {"ranks": 8},
    ],
)
def test_invalid_settings_are_rejected(values):
    with pytest.raises(ValidationError):
        make_config(**values)


# Injection ---------------------------------------------------------------------------------


def make_adapter(config, weights, **values):
    return LoRAAdapter(
        **{
            "name": "test",
            "config": config,
            "weights": weights,
            "modality": "eeg",
            "encoder_name": "test",
            "encoder_revision": "0" * 40,
            "encoder_sha": "0" * 64,
            "encoder_repo_sha": "0" * 40,
            **values,
        }
    )


@pytest.fixture(scope="module", params=list(INPUTS))
def modality(request):
    return request.param


@pytest.fixture(scope="module")
def encoder(modality, tmp_path_factory):
    path = write_checkpoint(tmp_path_factory.mktemp("weights") / "encoder.npz", modality)
    return Encoder(path, modality)


def test_double_injection_raises(encoder):
    adapted = inject_lora(encoder, make_config())
    with pytest.raises(RuntimeError, match="already has LoRA layers"):
        inject_lora(adapted, make_config())
    with pytest.raises(RuntimeError, match="cannot be copied"):
        adapted.copy()


def test_injection_targets_match_config(encoder):
    attention = [f"block_{i}/attention/{name}" for i in range(DEPTH) for name in ATTENTION]
    for targets, expected in [
        (ATTENTION, attention),
        (["wo", "patch_projection"], ["input/patch_projection", *attention[3::4]]),
        (["block_1/attention/wk"], ["block_1/attention/wk"]),
        (["block_0/attention/wq", "wq"], attention[::4]),
    ]:
        config = make_config(target_modules=targets)
        assert [t["module_path"] for t in list_targets(encoder, config) if t["matches_target"]] == (
            expected
        )
        adapted = inject_lora(encoder, config)
        assert [path for path, _ in adapted.lora_targets()] == expected
        assert list(lora_layers(adapted)) == expected
        for target, (path, layer) in zip(
            list_targets(adapted), adapted.lora_targets(), strict=True
        ):
            assert isinstance(layer, LoRALinear)
            assert layer.A.path == f"encoder/{path}/A"
            assert target == {
                "module_path": path,
                "layer_name": path.split("/")[-1],
                "in_features": layer.A.shape[0],
                "out_features": layer.B.shape[1],
                "matches_target": True,
            }
    for missing in ("w1", "block_9/attention/wq", "attention/wq", ""):
        with pytest.raises(ValueError, match="no LoRA targets") as error:
            inject_lora(encoder, make_config(target_modules=["wq", missing]))
        assert repr(missing) in str(error.value) and "block_0/attention/wq" in str(error.value)


def test_injection_leaves_the_original_alone(encoder, modality):
    inputs = make_inputs(modality)
    trainable = [v.path for v in encoder.model.trainable_variables]
    weights = [v.numpy() for v in encoder.model.weights]
    before = encoder(inputs).numpy()
    adapted = inject_lora(encoder, make_config(target_modules=[*ATTENTION, "patch_projection"]))
    np.testing.assert_array_equal(adapted(inputs), before)
    for layer in lora_layers(adapted).values():
        fill(np.random.default_rng(0), layer)
        layer.base_layer.kernel.assign(layer.base_layer.kernel.numpy() * 2)
    assert np.abs(adapted(inputs) - before).max() > 1e-3
    np.testing.assert_array_equal(encoder(inputs), before)
    assert not lora_layers(encoder)
    assert [v.path for v in encoder.model.trainable_variables] == trainable
    for variable, value in zip(encoder.model.weights, weights, strict=True):
        np.testing.assert_array_equal(variable, value)


def test_every_wrapped_layer_is_in_use(encoder, modality):
    """Each update alone must change the output, or the encoder still calls the old layer."""
    inputs = make_inputs(modality)
    adapted = inject_lora(encoder, make_config(target_modules=[*ATTENTION, "patch_projection"]))
    before = adapted(inputs).numpy()
    for path, layer in lora_layers(adapted).items():
        layer.B.assign(np.full(layer.B.shape, 0.1))
        assert np.abs(adapted(inputs) - before).max() > 1e-6, path
        layer.B.assign(np.zeros(layer.B.shape))
    np.testing.assert_array_equal(adapted(inputs), before)


@pytest.mark.parametrize("rank", [1, 4, 8])
def test_trainable_param_count(encoder, rank):
    """The exact counts. What share of the real encoder this is, the integration tests say:
    these small encoders have almost no weights to compare with."""
    before = count_trainable_params(encoder)
    adapted = inject_lora(encoder, make_config(rank=rank))
    counts = count_trainable_params(adapted)
    assert before["lora_params"] == 0
    assert counts["lora_params"] == DEPTH * 4 * rank * (DIM + DIM)
    assert counts["trainable"] == counts["lora_params"]
    assert counts["base_params_frozen"] == before["total"]
    assert counts["total"] == before["total"] + counts["lora_params"]
    paths = [variable.path for variable in adapted.model.trainable_variables]
    assert len(paths) == DEPTH * 4 * 2
    assert all(path.endswith(("/A", "/B")) for path in paths)


def test_dropout_reaches_the_encoder_in_training_only(encoder, modality):
    adapted = inject_lora(encoder, make_config(dropout=0.5))
    for layer in lora_layers(adapted).values():
        fill(np.random.default_rng(0), layer)
    inputs = make_inputs(modality)
    np.testing.assert_array_equal(adapted(inputs), adapted(inputs))
    prepared = adapted._prepare(inputs)
    first, second = (adapted.model(prepared, training=True).tokens.numpy() for _ in range(2))
    assert np.abs(first - second).max() > 1e-6


def test_serialisation(encoder, modality, tmp_path):
    inputs = make_inputs(modality)
    adapted = inject_lora(encoder, make_config(dropout=0.1))
    for layer in lora_layers(adapted).values():
        fill(np.random.default_rng(0), layer)
    # The whole encoder as a SavedModel. This stores graphs, which need no Python class.
    adapted.save(tmp_path / "model")
    loaded = Encoder.from_savedmodel(tmp_path / "model", modality)
    np.testing.assert_array_equal(loaded(inputs), adapted(inputs))
    assert np.abs(loaded(inputs) - encoder(inputs)).max() > 1e-6


def test_a_layer_survives_keras_serialisation(tmp_path):
    rng = np.random.default_rng(0)
    lora = LoRALinear(make_dense(rng, 16, 24), make_config(rank=4, dropout=0.1, use_rslora=True))
    fill(rng, lora)
    x = make_x(rng, 5, 16)
    # Without custom_objects: the class must be registered with Keras.
    config = tf.keras.utils.serialize_keras_object(lora)
    rebuilt = tf.keras.utils.deserialize_keras_object(config)
    assert rebuilt.built
    rebuilt.set_weights(lora.get_weights())
    assert rebuilt.config == lora.config
    assert [v.name for v in rebuilt.trainable_variables] == ["A", "B"]
    np.testing.assert_array_equal(rebuilt(x), lora(x))
    # In a Keras model file, and as a SavedModel.
    model = tf.keras.Sequential([tf.keras.Input((16,)), lora])
    model.save(tmp_path / "model.keras")
    reloaded = tf.keras.models.load_model(tmp_path / "model.keras")
    np.testing.assert_array_equal(reloaded(x), lora(x))
    model.export(tmp_path / "exported", verbose=False)
    exported = tf.saved_model.load(tmp_path / "exported")
    np.testing.assert_array_equal(exported.serve(x), lora(x))
