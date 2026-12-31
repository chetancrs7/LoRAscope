"""The training loop, on small random encoders and the CPU, without MLflow."""

import json

import numpy as np
import pytest

from lorascope.encoder.input_layers import INVALID
from lorascope.lora import LoRAAdapter, lora_layers
from lorascope.training.callbacks import CheckpointCallback, Phase7ProbeSlot
from lorascope.training.trainer import read_marker
from tests.small_encoder import make_inputs
from tests.training_tools import Recorder, small_dataset, small_trainer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("modality", ["eeg", "fnirs"])
def test_mask_indices_name_the_encoders_tokens(modality, tmp_path):
    """Masked patches must change exactly the tokens that the loss looks at."""
    trainer = small_trainer(tmp_path, modality=modality)
    batch = next(iter(small_dataset(modality, 5, 0).batch(5)))
    x = batch["x"].numpy()
    np.testing.assert_array_equal(trainer._from_patches(trainer._to_patches(x)), x)

    inputs, target, indices = trainer._make_task(batch, np.random.default_rng(0))
    clean = {name: batch[name] for name in ("x", "channel_positions")}
    layer = ["input_projection"]
    before, after = (
        trainer.encoder.get_layer_activations(values, layer)[layer[0]].numpy()
        for values in (clean, {**clean, "x": inputs["x"]})
    )
    np.testing.assert_array_equal(np.argwhere((before != after).any(axis=-1)), indices)
    np.testing.assert_array_equal(target, trainer.encoder(clean))


def test_padded_channels_are_never_masked(tmp_path):
    trainer = small_trainer(tmp_path)
    batch = next(iter(small_dataset("eeg", 4, 0).batch(4)))
    x, positions = batch["x"].numpy(), batch["channel_positions"].numpy()
    x[:, 3:], positions[:, 3:] = 0, INVALID
    padded = {**batch, "x": batch["x"] * 0 + x, "channel_positions": positions}
    padded["channel_positions"] = batch["channel_positions"] * 0 + positions
    times = trainer._to_patches(x).shape[2]
    for seed in range(5):
        _, _, indices = trainer._make_task(padded, np.random.default_rng(seed))
        assert indices[:, 1].max() < 3 * times


@pytest.mark.parametrize("space", ["latent_space", "input_space"])
def test_training_lowers_the_loss_and_changes_only_the_adapter(space, tmp_path):
    recorder = Recorder()
    trainer = small_trainer(
        tmp_path, recorder, max_steps=80, **{"objective.space": space, "lora.dropout": 0}
    )
    inputs = make_inputs("eeg")
    original = trainer.encoder(inputs).numpy()
    np.testing.assert_array_equal(trainer.adapted(inputs), original)
    frozen = [v for v in trainer.model.weights if not v.trainable]
    before = [variable.numpy() for variable in frozen]
    matrices = [variable.numpy() for variable in trainer.variables]

    metrics = trainer.train()
    assert metrics["final_step"] == 80
    assert metrics["initial_val_loss"] == recorder.evals[0]["val_loss"]
    assert metrics["val_loss"] < 0.97 * metrics["initial_val_loss"]
    early, late = (np.mean([recorder.steps[i]["loss"] for i in range(a, a + 10)]) for a in (1, 71))
    assert late < 0.95 * early

    for variable, value in zip(frozen, before, strict=True):
        np.testing.assert_array_equal(variable, value, err_msg=variable.path)
    for variable, value in zip(trainer.variables, matrices, strict=True):
        assert np.any(variable.numpy() != value), variable.path
    np.testing.assert_array_equal(trainer.encoder(inputs), original)
    assert np.abs(trainer.adapted(inputs) - original).max() > 1e-3

    saved = LoRAAdapter.load(trainer.adapter_dir)
    for path, layer in lora_layers(trainer.adapted).items():
        np.testing.assert_array_equal(saved.weights[path]["B"], layer.B)
    values = saved.training_metadata
    assert values["config_hash"] == trainer.config.config_hash()
    assert (values["condition"], values["seed"], values["max_steps"]) == ("eeg_rest_pd", 42, 80)
    assert (values["final_step"], values["run_id"]) == (80, "r1")
    assert values["final_loss"] == metrics["final_loss"]
    assert values["val_loss"] == metrics["val_loss"]


def test_learning_rate_warms_up_and_decays(tmp_path):
    recorder = Recorder()
    small_trainer(tmp_path, recorder, max_steps=20, warmup_steps=5, lr=1e-2).train()
    rates = [recorder.steps[i]["lr"] for i in range(1, 21)]
    assert rates[0] == pytest.approx(1e-2 / 5)  # the first step already counts
    assert rates[5] == max(rates) == pytest.approx(1e-2)
    assert np.all(np.diff(rates[:6]) > 0) and np.all(np.diff(rates[5:]) < 0)
    assert rates[-1] < 0.02 * 1e-2


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    """A run with the default settings, to compare others with."""
    recorder = Recorder()
    trainer = small_trainer(tmp_path_factory.mktemp("plain"), recorder, CheckpointCallback(10))
    trainer.train()
    return trainer, recorder


def test_gradients_are_clipped(tmp_path):
    """Adam hides the scale of its gradients, unless they are far below its epsilon."""
    changes = {}
    for limit in (1.0, 1e-15):
        recorder = Recorder()
        trainer = small_trainer(
            tmp_path, recorder, name=str(limit), grad_clip_norm=limit, max_steps=10
        )
        trainer.train()
        changes[limit] = max(np.abs(v).max() for v in trainer.variables if v.path.endswith("B"))
        assert recorder.steps[1]["grad_norm"] > 1e-6  # logged as it was before clipping
    assert changes[1e-15] < 1e-6 < 1e-3 < changes[1.0]


def test_an_interrupted_run_continues_as_if_nothing_had_happened(tmp_path):
    """With dropout and the auxiliary head, whose states must be restored as well."""
    settings = {"aux_head": {"lr": 1e-2}, "lora.dropout": 0.3}
    whole = Recorder()
    trainer = small_trainer(tmp_path, whole, CheckpointCallback(10), name="whole", **settings)
    expected = trainer.train()
    # Dropout is for training only: evaluating again gives the same loss.
    assert trainer.evaluate(trainer.dataset["val"])["val_loss"] == expected["val_loss"]

    first = Recorder(stop_at=13)
    trainer = small_trainer(tmp_path, CheckpointCallback(10), first, **settings)
    with pytest.raises(KeyboardInterrupt):
        trainer.train()
    assert read_marker(trainer.checkpoint_dir)["step"] == 10

    second = Recorder()
    trainer = small_trainer(tmp_path, CheckpointCallback(10), second, **settings)
    assert trainer.start_step == 10
    assert trainer.train() == expected
    assert first.steps | second.steps == whole.steps
    assert list(second.steps) == list(range(11, 21))
    assert {step: first.steps[step] for step in (11, 12, 13)} == {
        step: second.steps[step] for step in (11, 12, 13)
    }
    assert (list(first.evals), list(second.evals)) == ([0, 10], [20])
    assert first.evals | second.evals == whole.evals
    assert "val_aux_accuracy" in whole.evals[20]

    done = Recorder()
    trainer = small_trainer(tmp_path, done, **settings)
    assert trainer.train() == expected
    assert not done.steps and not done.evals


def test_other_settings_cannot_resume_a_run(plain):
    trainer, _ = plain
    with pytest.raises(ValueError, match="other settings"):
        small_trainer(trainer.checkpoint_dir.parent, seed=1)


def test_a_broken_checkpoint_does_not_replace_a_good_one(tmp_path, monkeypatch):
    trainer = small_trainer(tmp_path)
    trainer.save_checkpoint(10)
    monkeypatch.setattr(np, "savez", lambda *_, **__: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        trainer.save_checkpoint(20)
    monkeypatch.undo()
    assert [folder.name for folder in trainer.list_checkpoints()] == ["step_000010"]
    assert small_trainer(tmp_path).start_step == 10


def test_only_the_last_checkpoints_are_kept(tmp_path):
    trainer = small_trainer(tmp_path, CheckpointCallback(4, keep_last_k=2), max_steps=18)
    trainer.train()
    names = [folder.name for folder in trainer.list_checkpoints()]
    assert names == ["step_000016", "step_000018"]


def test_the_auxiliary_head_does_not_influence_the_adapter(plain, tmp_path):
    without, with_head = plain[1], Recorder()
    small_trainer(tmp_path, with_head, aux_head={"lr": 1e-2}).train()
    assert with_head.steps == without.steps
    assert set(with_head.evals[20]) == {"val_loss", "val_aux_accuracy", "val_aux_auc"}
    assert with_head.evals[20]["val_loss"] == without.evals[20]["val_loss"]


def test_a_seed_gives_one_result(plain, tmp_path):
    """Also with a probe slot, which only takes notes."""
    again, other = Recorder(), Recorder()
    queue = tmp_path / "probes/attention.jsonl"
    small_trainer(tmp_path, again, Phase7ProbeSlot(queue), name="a").train()
    small_trainer(tmp_path, other, name="b", seed=1).train()
    assert again.steps == plain[1].steps and again.evals == plain[1].evals
    assert other.steps != again.steps
    lines = [json.loads(line) for line in queue.read_text().splitlines()]
    assert lines == [{"step": step, "run_id": "r1"} for step in (0, 10, 20)]


def test_other_trainable_weights_are_an_error(tmp_path, monkeypatch):
    from lorascope.training import trainer as module

    def leaky(encoder, config):
        adapted = inject(encoder, config)
        adapted.model.norm.scale.trainable = True
        return adapted

    inject = module.inject_lora
    monkeypatch.setattr(module, "inject_lora", leaky)
    with pytest.raises(RuntimeError, match="only LoRA matrices may be trainable"):
        small_trainer(tmp_path)


def test_a_loss_that_is_not_finite_stops_the_training(tmp_path):
    trainer = small_trainer(tmp_path)
    trainer.variables[0].assign(np.full(trainer.variables[0].shape, np.nan))
    batch = next(iter(trainer.dataset["train"].batch(4)))
    with pytest.raises(FloatingPointError, match="step 1"):
        trainer._run_step(batch, 1)
