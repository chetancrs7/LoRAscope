"""What happens around the training steps: logging, checkpoints, and a place for probes.

A callback sees the whole trainer as ``self.trainer``, with the frozen encoder in
``trainer.encoder`` and the adapted one in ``trainer.adapted``. Phase 7 can therefore add
probes as callbacks, without changing the training loop.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from lorascope.training import tracking

if TYPE_CHECKING:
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


class Phase7ProbeSlot(Callback):
    """Marks a place for a mechanistic probe. It does not probe anything.

    After every evaluation it appends a line with the step and the run to ``queue_path``.
    Phase 7 will replace it with a callback that runs probes and logs the results to the same
    run.
    """

    def __init__(self, queue_path: str | Path) -> None:
        self.queue_path = Path(queue_path)

    def on_eval_end(self, step: int, logs: Logs) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        with self.queue_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"step": step, "run_id": self.trainer.run_id}) + "\n")
