"""Records training runs and adapters with MLflow.

A run holds settings, metrics and the small adapter folder. It never holds recordings or
encoder weights.
"""

import itertools
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient

from lorascope.lora import LoRAAdapter
from lorascope.training import mlflow_flavour
from lorascope.training.config import ResolvedTrainConfig

#: The folder in a run's artifacts that holds the adapter.
ARTIFACT_PATH = "adapter"
#: MLflow accepts at most this many parameters in one call.
MAX_PARAMS = 100


def connect(tracking_uri: str) -> None:
    """Use the MLflow store at ``tracking_uri``."""
    if tracking_uri.startswith("file:") or ":" not in tracking_uri:
        # MLflow no longer develops its file store and refuses it unless this is set. It still
        # has all that is needed here. sqlite:///mlflow.db is the alternative.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri(tracking_uri)


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested settings with dotted names. Lists become JSON."""
    flat: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, Mapping) and value:
            flat |= flatten(value, f"{prefix}{key}.")
        else:
            flat[prefix + key] = json.dumps(value) if isinstance(value, list | dict) else value
    return flat


def git_state() -> dict[str, str]:
    """The commit of the working directory, and whether it has uncommitted changes."""

    def git(*arguments: str) -> str | None:
        result = subprocess.run(["git", *arguments], capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    commit, changes = git("rev-parse", "HEAD"), git("status", "--porcelain")
    if commit is None or changes is None:
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit, "git_dirty": str(bool(changes)).lower()}


def start_run(
    resolved_config: ResolvedTrainConfig, encoder_sha: str, run_id: str | None = None
) -> mlflow.ActiveRun:
    """Start a run and record its settings, or continue the run ``run_id``.

    Use the result in a ``with`` statement: it ends the run, and marks it as failed after an
    exception.
    """
    config = resolved_config
    connect(config.tracking.tracking_uri)
    mlflow.set_experiment(config.tracking.experiment_name)
    if run_id is not None:
        return mlflow.start_run(run_id=run_id)
    run = mlflow.start_run(run_name=config.tracking.run_name)
    try:
        params = iter(flatten(config.model_dump(mode="json")).items())
        while chunk := dict(itertools.islice(params, MAX_PARAMS)):
            mlflow.log_params(chunk)
        mlflow.set_tags(
            {
                "config_hash": config.config_hash(),
                "encoder_sha": encoder_sha,
                "dataset_id": config.data.dataset_id,
                **git_state(),
            }
        )
        mlflow.log_text(config.to_yaml(), "config.yaml")
    except BaseException:
        mlflow.end_run("FAILED")
        raise
    return run


def logged_steps() -> dict[str, int]:
    """The last step of every metric that the active run already has."""
    run = mlflow.active_run()
    assert run is not None
    client = MlflowClient()
    names = client.get_run(run.info.run_id).data.metrics
    return {
        name: max(entry.step for entry in client.get_metric_history(run.info.run_id, name))
        for name in names
    }


def log_step(metrics: Mapping[str, float], step: int) -> None:
    mlflow.log_metrics(dict(metrics), step=step)


def log_probe_metrics(metrics: Mapping[str, float], step: int) -> None:
    """Log the results of the probes. ``probe/`` groups them in MLflow's user interface."""
    mlflow.log_metrics({f"probe/{name}": value for name, value in metrics.items()}, step=step)


def log_probe_artifacts(artifacts: Mapping[str, Path], artifact_path: str = "probes") -> None:
    """Log the files of the probes, given by name, to a folder of the run's artifacts."""
    for path in artifacts.values():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_final_metrics(metrics: Mapping[str, float]) -> None:
    mlflow.log_metrics(dict(metrics))


def log_adapter(adapter: LoRAAdapter, local_path: Path) -> None:
    """Write ``adapter`` to ``local_path`` in the flavour's format, and log that folder."""
    mlflow_flavour.save_model(adapter, local_path)
    mlflow.log_artifacts(str(local_path), artifact_path=ARTIFACT_PATH)
    mlflow.set_tags(
        {
            "adapter_name": adapter.name,
            "adapter_params": adapter.total_params(),
            "adapter_bytes": adapter.byte_size(),
        }
    )


def register_adapter(adapter_name: str, config: ResolvedTrainConfig) -> str | None:
    """Register the active run's adapter, and point the configured aliases to it.

    Returns the new version, or None if the configuration does not ask for it. A run is
    registered only once, even if it was interrupted right after that and then resumed.
    """
    settings = config.tracking
    if not settings.register_model:
        return None
    run = mlflow.active_run()
    assert run is not None
    client, run_id = MlflowClient(), run.info.run_id
    earlier = client.search_model_versions(f"name='{settings.register_name}'")
    versions = [entry.version for entry in earlier if entry.run_id == run_id]
    if versions:
        version = versions[0]
    else:
        uri = f"runs:/{run_id}/{ARTIFACT_PATH}"
        version = mlflow.register_model(
            uri, settings.register_name, tags={"adapter_name": adapter_name}
        ).version
    for alias in (settings.register_alias, *settings.extra_aliases):
        client.set_registered_model_alias(settings.register_name, alias, version)
    mlflow.set_tag("registered_version", str(version))
    return str(version)
