"""Trains the LoRA matrices of an adapted encoder."""

import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra.utils
import numpy as np
import numpy.typing as npt
import tensorflow as tf

from lorascope.encoder import Encoder
from lorascope.encoder.input_layers import INVALID
from lorascope.lora import LoRAAdapter, LoRAConfig, apply_adapter, inject_lora, lora_layers
from lorascope.lora.adapter import REFS
from lorascope.training.callbacks import Callback
from lorascope.training.config import ResolvedTrainConfig
from lorascope.training.objectives import AuxLinearHead, MaskedReconstruction, split_batches

Array = npt.NDArray[Any]

MARKER, STATE_FILE = "last_step", "training_state.npz"
#: Keep the random numbers for batches, training masks and validation masks apart.
BATCHES, TRAIN_MASKS, VAL_MASKS = range(3)
#: How many batches of complete windows the readout of ``input_space`` is fitted on.
READOUT_BATCHES = 16


def read_marker(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """The newest checkpoint's step, run, metrics and configuration, or None without one."""
    file = Path(checkpoint_dir, MARKER)
    if not file.exists():
        return None
    marker: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    return marker


class AdapterTrainer:
    """Trains an adapter for ``encoder``, which itself is not modified.

    ``dataset`` has the keys ``train`` and ``val``. The elements of both are single windows: a
    dictionary with ``x``, ``channel_positions`` and ``label``. The same configuration gives
    the same result, also when the training is interrupted and resumed. For that, ``prepare``
    sets the global random seeds and makes TensorFlow use deterministic operations.

    Some GPU operations have no deterministic version. TensorFlow then raises an error, so a
    result never varies silently. Set ``TF_DETERMINISTIC_OPS=1`` to have this from the start
    of a program, as the tests do.
    """

    def __init__(
        self,
        resolved_config: ResolvedTrainConfig,
        encoder: Encoder,
        dataset: Mapping[str, tf.data.Dataset],
        adapter_config: LoRAConfig,
        callbacks: Sequence[Callback] = (),
        *,
        run_id: str | None = None,
        refs: str | Path = REFS,
    ) -> None:
        self.config = resolved_config
        self.encoder = encoder
        self.dataset = dataset
        self.adapter_config = adapter_config
        self.callbacks = callbacks
        self.run_id = run_id
        self.refs = refs
        self.checkpoint_dir = Path(resolved_config.checkpoint_dir)
        self.adapter_dir = self.checkpoint_dir / "adapter"
        self.start_step = 0
        self.metrics: dict[str, float] = {}

    def prepare(self) -> None:
        """Build everything that training needs, and load the last checkpoint if there is one."""
        config = self.config
        tf.keras.utils.set_random_seed(config.seed)
        tf.config.experimental.enable_op_determinism()

        self.adapted = inject_lora(self.encoder, self.adapter_config)
        assert self.adapted.model is not None
        self.model = self.adapted.model
        self.variables = self.model.trainable_variables
        if other := [v.path for v in self.variables if v.path.split("/")[-1] not in ("A", "B")]:
            raise RuntimeError(f"only LoRA matrices may be trainable, but these are too: {other}")

        self.schedule = self._make_schedule()
        self.optimizer = tf.keras.optimizers.AdamW(self.schedule, weight_decay=config.weight_decay)
        self.optimizer.build(self.variables)
        self.objective: MaskedReconstruction = hydra.utils.instantiate(
            config.objective.model_dump()
        )
        if config.objective.space == "input_space":
            self._fit_readout()
        self.aux_head = None
        if config.aux_head is not None:
            labels = [int(row["label"]) for row in self.dataset["train"]]
            self.aux_head = AuxLinearHead(
                self.encoder.config.dim, max(labels) + 1, config.aux_head.lr
            )
        # Without AutoGraph, which these functions do not need, the graphs are built faster.
        options: dict[str, Any] = {"autograph": False, "reduce_retracing": True}
        self._train_step = tf.function(self._compute_train_step, **options)
        self._eval_step = tf.function(self._compute_eval_step, **options)

        self._restore()
        for callback in self.callbacks:
            callback.trainer = self

    def train(self) -> dict[str, float]:
        """Train up to ``max_steps``, save the adapter, and return the final metrics."""
        config, step = self.config, self.start_step
        for callback in self.callbacks:
            callback.on_train_begin({"step": step})
        if step == 0:
            self._evaluate_at(0)
            self.metrics["initial_val_loss"] = self.metrics["val_loss"]
        rng = np.random.default_rng([config.seed, BATCHES])
        batches = split_batches(self.dataset["train"], config.batch_size, rng, start=step)
        while step < config.max_steps:
            step += 1
            logs = self._run_step(next(batches), step)
            self.metrics |= {"final_step": step, "final_loss": logs["loss"]}
            if step % config.eval_every_steps == 0 or step == config.max_steps:
                self._evaluate_at(step)
            for callback in self.callbacks:
                callback.on_step_end(step, logs)
        self.make_adapter().save(self.adapter_dir)
        for callback in self.callbacks:
            callback.on_train_end(self.metrics)
        return dict(self.metrics)

    def evaluate(self, dataset: tf.data.Dataset) -> dict[str, float]:
        """The loss over all windows, and the scores of the auxiliary head if there is one.

        The masks are the same at every call, so the values of different steps are comparable.
        """
        total, count = 0.0, 0
        logits, labels = [], []
        for i, batch in enumerate(dataset.batch(self.config.batch_size)):
            rng = np.random.default_rng([self.config.seed, VAL_MASKS, i])
            inputs, target, indices = self._make_task(batch, rng)
            loss, scores = self._eval_step(inputs, target, indices)
            total += float(loss) * len(indices)
            count += len(indices)
            logits.append(scores)
            labels.append(batch["label"])
        metrics = {"val_loss": total / count}
        if self.aux_head is not None:
            values = self.aux_head.scores(np.concatenate(logits), np.concatenate(labels))
            metrics |= {f"val_aux_{name}": value for name, value in values.items()}
        return metrics

    # Checkpoints ---------------------------------------------------------------------------

    def make_adapter(self) -> LoRAAdapter:
        """The adapter as it is now, with the origin of its weights."""
        names = ("final_step", "final_loss", "val_loss")
        metadata = {
            "condition": self.config.condition,
            "seed": self.config.seed,
            "max_steps": self.config.max_steps,
            **{name: self.metrics.get(name) for name in names},
            "config_hash": self.config.config_hash(),
            "run_id": self.run_id,
        }
        name = self.config.tracking.run_name
        return LoRAAdapter.from_encoder(
            name, self.adapted, training_metadata=metadata, refs=self.refs
        )

    def list_checkpoints(self) -> list[Path]:
        """The checkpoint folders, oldest first."""
        return sorted(self.checkpoint_dir.glob("step_" + "[0-9]" * 6))

    def save_checkpoint(self, step: int) -> Path:
        """Write the adapter and all that is needed to continue from ``step``.

        The marker is written last, and each part replaces its predecessor in one go. If the
        program stops at any point, the marker therefore names a complete checkpoint.
        """
        folder = self.checkpoint_dir / f"step_{step:06d}"
        temporary = folder.with_suffix(".tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        self.make_adapter().save(temporary)
        arrays: dict[str, Any] = self._state_arrays()
        np.savez(temporary / STATE_FILE, **arrays)
        shutil.rmtree(folder, ignore_errors=True)
        temporary.rename(folder)

        marker = {
            "step": step,
            "run_id": self.run_id,
            "config_hash": self.config.config_hash(),
            "metrics": self.metrics,
        }
        file = self.checkpoint_dir / f"{MARKER}.tmp"
        file.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        os.replace(file, self.checkpoint_dir / MARKER)
        return folder

    def _state_variables(self) -> list[Any]:
        """What changes during training besides A and B: moments, step count, dropout seeds."""
        dropouts = [layer.dropout_layer for layer in lora_layers(self.adapted).values()]
        seeds = [layer.seed_generator.state for layer in dropouts if layer is not None]
        return [
            *self.optimizer.variables,
            *seeds,
            *(self.aux_head.variables if self.aux_head is not None else ()),
        ]

    def _state_arrays(self) -> dict[str, Array]:
        return {f"{i:04d}": np.asarray(v) for i, v in enumerate(self._state_variables())}

    def _restore(self) -> None:
        marker = read_marker(self.checkpoint_dir)
        if marker is None:
            return
        if marker["config_hash"] != self.config.config_hash():
            raise ValueError(
                f"{self.checkpoint_dir} holds a run with other settings. "
                "Use the same settings to resume it, or another checkpoint_dir"
            )
        folder = self.checkpoint_dir / f"step_{marker['step']:06d}"
        apply_adapter(self.adapted, LoRAAdapter.load(folder))
        variables = self._state_variables()
        with np.load(folder / STATE_FILE) as file:
            if len(file.files) != len(variables):
                raise ValueError(f"{folder / STATE_FILE} does not fit these settings")
            for name, variable in zip(sorted(file.files), variables, strict=True):
                variable.assign(file[name])
        self.start_step = marker["step"]
        self.metrics = marker["metrics"]

    # Steps ---------------------------------------------------------------------------------

    def _make_schedule(self) -> Any:
        """A linear warmup to ``lr``, then half a cosine to zero at ``max_steps``."""
        lr, warmup = self.config.lr, self.config.warmup_steps
        steps = self.config.max_steps - warmup
        if warmup == 0:
            return tf.keras.optimizers.schedules.CosineDecay(lr, steps)
        # From lr / warmup and not from 0, or the first step would have no effect.
        return tf.keras.optimizers.schedules.CosineDecay(
            lr / warmup, steps, warmup_target=lr, warmup_steps=warmup
        )

    def _to_patches(self, x: Array) -> Array:
        """``(windows, channels, samples)`` as ``(windows, spaces, times, samples per token)``."""
        settings = self.encoder.config.input
        members, size = settings.channels_per_patch, settings.patch_samples
        windows, channels, samples = x.shape
        if samples % size:
            raise ValueError(f"windows of {samples} samples are not whole patches of {size}")
        x = x.reshape(windows, channels // members, members, samples // size, size)
        return x.transpose(0, 1, 3, 2, 4).reshape(windows, channels // members, samples // size, -1)

    def _from_patches(self, patches: Array) -> Array:
        settings = self.encoder.config.input
        members, size = settings.channels_per_patch, settings.patch_samples
        windows, spaces, times, _ = patches.shape
        x = patches.reshape(windows, spaces, times, members, size).transpose(0, 1, 3, 2, 4)
        return x.reshape(windows, spaces * members, times * size)

    def _make_task(self, batch: Any, rng: np.random.Generator) -> tuple[Any, tf.Tensor, Array]:
        """The masked inputs, the target, and the indices of the masked tokens."""
        inputs = {name: value for name, value in batch.items() if name != "label"}
        patches = self._to_patches(inputs["x"].numpy())
        padded = (inputs["channel_positions"].numpy() == np.float32(INVALID)).all(axis=-1)
        valid = ~padded[:, :: self.encoder.config.input.channels_per_patch]
        masked, indices = self.objective.mask(patches, rng, valid)
        if self.objective.space == "input_space":
            windows, spaces, times, samples = patches.shape
            target = tf.constant(patches.reshape(windows, spaces * times, samples))
        else:
            target = self.encoder.get_layer_activations(inputs, ["output"])["output"]
        return (
            self.adapted.prepare({**inputs, "x": self._from_patches(masked)}),
            target,
            indices,
        )

    def _compute_train_step(
        self, inputs: Any, target: tf.Tensor, indices: tf.Tensor, labels: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
        values = [variable.value for variable in self.variables]
        # Watching only A and B saves the memory for gradients of frozen weights.
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(values)
            tokens = self.model(inputs, training=True).tokens
            loss = self.objective.compute_loss(target, self.objective.predict(tokens), indices)
        gradients, norm = tf.clip_by_global_norm(
            tape.gradient(loss, values), self.config.grad_clip_norm
        )
        self.optimizer.apply_gradients(zip(gradients, self.variables, strict=True))
        if self.aux_head is not None:
            self.aux_head.train_step(tokens, labels)
        return loss, norm

    def _compute_eval_step(
        self, inputs: Any, target: tf.Tensor, indices: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor]:
        tokens = self.model(inputs, training=False).tokens
        loss = self.objective.compute_loss(target, self.objective.predict(tokens), indices)
        return loss, tf.zeros(()) if self.aux_head is None else self.aux_head.logits(tokens)

    def _run_step(self, batch: Any, step: int) -> dict[str, float]:
        rng = np.random.default_rng([self.config.seed, TRAIN_MASKS, step])
        inputs, target, indices = self._make_task(batch, rng)
        lr = float(self.schedule(step - 1))
        loss, norm = self._train_step(inputs, target, tf.constant(indices), batch["label"])
        logs = {"loss": float(loss), "lr": lr, "grad_norm": float(norm)}
        if not all(map(math.isfinite, logs.values())):
            raise FloatingPointError(f"step {step} is not finite: {logs}")
        return logs

    def _evaluate_at(self, step: int) -> None:
        metrics = self.evaluate(self.dataset["val"])
        self.metrics |= metrics
        for callback in self.callbacks:
            callback.on_eval_end(step, metrics)

    def _fit_readout(self) -> None:
        tokens, patches = [], []
        for batch in self.dataset["train"].batch(self.config.batch_size).take(READOUT_BATCHES):
            inputs = {name: value for name, value in batch.items() if name != "label"}
            output = self.encoder.get_layer_activations(inputs, ["output"])["output"].numpy()
            valid = output.any(axis=-1)
            tokens.append(output[valid])
            signal = self._to_patches(inputs["x"].numpy())
            patches.append(signal.reshape(*output.shape[:2], -1)[valid])
        self.objective.fit_readout(np.concatenate(tokens), np.concatenate(patches))
