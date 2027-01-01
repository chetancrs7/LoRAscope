"""What happens around the training steps: logging, probes and checkpoints.

A callback sees the whole trainer as ``self.trainer``, with the frozen encoder in
``trainer.encoder`` and the adapted one in ``trainer.adapted``.
"""

import shutil
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import mlflow
import tensorflow as tf

from lorascope.training import tracking

if TYPE_CHECKING:
    from lorascope.probes.runner import ProbeRunner
    from lorascope.training.trainer import AdapterTrainer

Logs = Mapping[str, Any]


class Callback:
    """Does nothing. ``trainer`` is set before the first call.

    At one step the order is: ``on_eval_end``, if an evaluation is due, and then
    ``on_step_end``. Step 0 is an evaluation before any training.
    """

    trainer: "AdapterTrainer"

    def on_train_begin(self, logs: Logs) -> None: ...

    def on_step_end(self, step: int, logs: Logs) -> None: ...

    def on_eval_end(self, step: int, logs: Logs) -> None: ...

    def on_train_end(self, logs: Logs) -> None: ...


class LoraMLflowCallback(Callback):
    """Logs to the active MLflow run, and registers the adapter at the end.

    Put it before ``CheckpointCallback``: then a checkpoint never holds a step that was not
    logged. A resumed run repeats the steps after its last checkpoint, and those that were
    already logged are not logged again.
    """

    #: Names in the logs, and names in MLflow.
    STEP: ClassVar = {"loss": "train_loss", "lr": "lr", "grad_norm": "grad_norm"}
    EVAL: ClassVar = {
        "val_loss": "val_loss",
        "val_aux_accuracy": "aux_head_accuracy",
        "val_aux_auc": "aux_head_auc",
    }

    def __init__(self) -> None:
        self.registered_version: str | None = None
        self._logged: dict[str, int] = {}

    def on_train_begin(self, logs: Logs) -> None:
        self._logged = tracking.logged_steps()

    def on_step_end(self, step: int, logs: Logs) -> None:
        self._log({self.STEP[name]: logs[name] for name in self.STEP if name in logs}, step)

    def on_eval_end(self, step: int, logs: Logs) -> None:
        self._log({self.EVAL[name]: logs[name] for name in self.EVAL if name in logs}, step)

    def on_train_end(self, logs: Logs) -> None:
        final = {name if name.startswith(("final", "initial")) else f"final_{name}": value
                 for name, value in logs.items()}  # fmt: skip
        tracking.log_final_metrics({k: v for k, v in final.items() if k not in self._logged})
        config = self.trainer.config
        if config.tracking.log_model:
            adapter = self.trainer.make_adapter()
            tracking.log_adapter(adapter, self.trainer.adapter_dir)
            self.registered_version = tracking.register_adapter(adapter.name, config)

    def _log(self, metrics: dict[str, float], step: int) -> None:
        new = {name: value for name, value in metrics.items() if step > self._logged.get(name, -1)}
        if new:
            tracking.log_step(new, step)


class CheckpointCallback(Callback):
    """Saves the adapter and the state of the training every ``save_every_steps``, and at the
    last step. Only the newest ``keep_last_k`` checkpoints are kept, if that is set."""

    def __init__(self, save_every_steps: int, keep_last_k: int | None = None) -> None:
        self.save_every_steps = save_every_steps
        self.keep_last_k = keep_last_k

    def on_step_end(self, step: int, logs: Logs) -> None:
        if step % self.save_every_steps and step != self.trainer.config.max_steps:
            return
        self.trainer.save_checkpoint(step)
        if self.keep_last_k is not None:
            for folder in self.trainer.list_checkpoints()[: -self.keep_last_k]:
                shutil.rmtree(folder)


class MechanisticProbeCallback(Callback):
    """Probes the adapter every ``every_n_steps``, and after the last step.

    The ``ProbeRunner`` logs the results to the active MLflow run, at the step of the training.
    ``val_dataset`` has dictionaries of windows, of which the first is used every time.

    Put it before ``CheckpointCallback``: then a checkpoint never holds a step whose probes
    are missing. Steps that a resumed run repeats are not probed again.
    """

    def __init__(
        self, probe_runner: "ProbeRunner", every_n_steps: int, val_dataset: tf.data.Dataset
    ) -> None:
        self.probe_runner = probe_runner
        self.every_n_steps = every_n_steps
        self.windows = next(iter(val_dataset.take(1).as_numpy_iterator()))
        self._last_step = -1

    def on_train_begin(self, logs: Logs) -> None:
        if mlflow.active_run() is not None:
            steps = tracking.logged_steps().items()
            self._last_step = max(
                (step for name, step in steps if name.startswith("probe/")), default=-1
            )

    def on_step_end(self, step: int, logs: Logs) -> None:
        due = step % self.every_n_steps == 0 or step == self.trainer.config.max_steps
        if due and step > self._last_step:
            self.probe_runner.run(self.windows, step, mlflow.active_run())
