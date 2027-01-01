"""Runs the probes that a request asks for. Everything here is slow: call it in a thread."""

import contextlib
import json
import logging
import math
import re
import shutil
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import mlflow
import tensorflow as tf

from lorascope.api.cache import AdapterCache, EncoderCache
from lorascope.api.corpus import Batch, Corpus
from lorascope.api.errors import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    NotReadyError,
    UnsupportedLayerError,
)
from lorascope.api.middleware import request_id
from lorascope.api.registry import AdapterRegistryClient, mlflow_errors
from lorascope.api.schemas import (
    AdapterRef,
    AdapterSummary,
    CKARequest,
    CKAResponse,
    CompareRequest,
    CompareResponse,
    RunProbeRequest,
    RunProbeResponse,
)
from lorascope.api.settings import APISettings
from lorascope.encoder import Encoder
from lorascope.probes.activations import (
    default_layers,
    layer_activations,
    select_tokens,
    valid_tokens,
)
from lorascope.probes.cka import cka_matrix
from lorascope.probes.config import LinearProbeConfig, ProbeConfig
from lorascope.probes.layer_ablation import adapted_blocks
from lorascope.probes.runner import ProbeRunner, write_artifacts
from lorascope.training import tracking

logger = logging.getLogger(__name__)

RESULT_ID = r"^[0-9a-f]{32}$"
#: Where the API serves the files of a result.
RESULT_URL = "/api/artifacts"


class ProbeService:
    """Resolves what a request names, computes, and writes the files of the result.

    Requests are computed one after another. Two at once would need twice the GPU memory, and
    layer ablation switches parts of an adapted encoder off for a moment.
    """

    def __init__(
        self,
        settings: APISettings,
        registry: AdapterRegistryClient,
        corpus: Corpus,
        encoders: EncoderCache,
        adapters: AdapterCache,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.corpus = corpus
        self.encoders = encoders
        self.adapters = adapters
        self._lock = threading.Lock()

    def cka(self, request: CKARequest) -> CKAResponse:
        """Compare the layers of two adapters, or of an adapter and the frozen encoder."""
        a = self._find(request.adapter_a)
        b = None if request.adapter_b is None else self._find(request.adapter_b)
        with self._computing():
            batch = self._load(request, *([a] if b is None else [a, b]))
            first = self._encoder(a)
            second = self.encoders.get(a.modality) if b is None else self._encoder(b)
            names = self._layers(first, request.layer_names)

            activations = [
                layer_activations(encoder, _inputs(batch), [*names, "output"])
                for encoder in (first, second)
            ]
            valid = valid_tokens(activations[0]["output"])
            rows, columns = (
                select_tokens({name: x[name] for name in names}, valid, ProbeConfig().max_tokens)
                for x in activations
            )
            result = cka_matrix(rows, columns, request.kernel)
            matrix = result["matrix"].numpy()
            per_layer = {name: float(value) for name, value in result["per_layer"].items()}
            files = {"cka_matrix.npy": matrix, "layer_order.json": names}

            run_id = None
            if request.log_to_mlflow:
                with self._mlflow_run("cka", batch, a, b) as run:
                    run_id = str(run.info.run_id)
                    paths = self._write(files, run_id)
                    tracking.log_probe_artifacts(paths, "probes")
                    # As in the probe runner, a layer's name has no slash in a metric.
                    flat = {f"cka/{k.replace('/', '_')}": v for k, v in per_layer.items()}
                    tracking.log_probe_metrics(flat, step=0)
            else:
                paths = self._write(files, uuid.uuid4().hex)
        return CKAResponse(
            adapter_a=_label(a),
            adapter_b=None if b is None else _label(b),
            condition=request.condition.name,
            per_layer=per_layer,
            matrix=matrix.tolist(),
            layer_order=names,
            run_id=run_id,
            artifacts=_links(paths.values()),
        )

    def compare(self, request: CompareRequest) -> CompareResponse:
        """Compare two adapters in several ways on the same windows."""
        a, b = self._find(request.adapter_a), self._find(request.adapter_b)
        if (a.name, a.version) == (b.name, b.version):
            raise InvalidRequestError(f"both adapters are {_label(a)}")
        with self._computing():
            batch = self._load(request, a, b)
            first, second = self._encoder(a), self._encoder(b)
            names = self._layers(first, request.layer_names)
            config = ProbeConfig(
                layer_names=tuple(names),
                batch_size=len(batch.indices),
                output_dir=self.settings.artifact_dir,
                linear_probe=LinearProbeConfig(max_windows=len(batch.indices)),
            )
            name = uuid.uuid4().hex
            runner = ProbeRunner(config, self.encoders.get(a.modality), first, name=name)
            result = runner.compare_two_adapters(first, second, batch.windows, request.include)
            self._prune()
        return CompareResponse(
            adapter_a=_label(a),
            adapter_b=_label(b),
            condition=request.condition.name,
            metrics=result["metrics"],
            artifacts=_links(self.settings.artifact_dir / name / f for f in result["artifacts"]),
            summary=summarize(_label(a), _label(b), request.condition.name, result),
        )

    def run(self, request: RunProbeRequest) -> RunProbeResponse:
        """Run the probes that Phase 7 runs during training."""
        adapter = self._find(request.adapter)
        given = request.probe_config or ProbeConfig()
        with self._computing():
            batch = self._load(request, adapter)
            frozen, adapted = self.encoders.get(adapter.modality), self._encoder(adapter)
            layers = None if given.layer_names is None else list(given.layer_names)
            names = self._layers(frozen, layers)
            blocks, chosen = adapted_blocks(adapted), given.layer_ablation.layer_indices
            if chosen != "all" and not set(chosen) <= set(blocks):
                raise InvalidRequestError(
                    "probe_config.layer_ablation.layer_indices has blocks without LoRA layers",
                    valid_indices=blocks,
                )
            config = given.model_copy(
                update={
                    "layer_names": tuple(names),
                    "batch_size": len(batch.indices),
                    "output_dir": self.settings.artifact_dir,
                }
            )
            run_id, name = None, uuid.uuid4().hex
            runner = ProbeRunner(config, frozen, adapted, name=name)
            if request.log_to_mlflow:
                with self._mlflow_run("probes", batch, adapter) as run:
                    name = run_id = str(run.info.run_id)
                    result = runner.run(batch.windows, step=0, mlflow_run=run)
            else:
                result = runner.run(batch.windows, step=0)
            self._prune()
        return RunProbeResponse(
            adapter=_label(adapter),
            condition=request.condition.name,
            metrics={k: v for k, v in result["metrics"].items() if math.isfinite(v)},
            artifacts=_links(self.settings.artifact_dir / name / f for f in result["artifacts"]),
            run_id=run_id,
        )

    def result_file(self, result_id: str, name: str) -> Path:
        """A file that an earlier request wrote."""
        folder = self.settings.artifact_dir / result_id
        # Compared with what is there, so that a name can never lead to another folder.
        names = [path.name for path in folder.iterdir()] if folder.is_dir() else []
        if name not in names:
            raise NotFoundError(f"there is no file {name!r} of the result {result_id}")
        return folder / name

    def _find(self, reference: AdapterRef) -> AdapterSummary:
        return self.registry.get_adapter(reference.name, reference.version, reference.alias)

    def _encoder(self, adapter: AdapterSummary) -> Encoder:
        try:
            return self.adapters.get(adapter.modality, adapter.name, adapter.version)
        except ValueError as error:  # from apply_adapter
            raise ConflictError(
                f"{_label(adapter)} was made for other encoder weights than those of this server"
            ) from error

    def _layers(self, encoder: Encoder, names: Sequence[str] | None) -> list[str]:
        if names is None:
            return list(default_layers(encoder))
        if unknown := [name for name in names if name not in encoder.layer_names]:
            raise UnsupportedLayerError(
                f"the encoder has no layers {unknown}", valid_layers=list(encoder.layer_names)
            )
        return list(dict.fromkeys(names))

    def _load(
        self, request: CKARequest | CompareRequest | RunProbeRequest, *adapters: AdapterSummary
    ) -> Batch:
        condition = self.corpus.condition(request.condition.name)
        for adapter in adapters:
            if adapter.modality != condition.modality:
                raise InvalidRequestError(
                    f"{_label(adapter)} is for {adapter.modality}, but {condition.name} has "
                    f"{condition.modality} recordings"
                )
        return self.corpus.load(request.condition)

    @contextlib.contextmanager
    def _computing(self) -> Iterator[None]:
        with self._lock:
            try:
                yield
            except tf.errors.ResourceExhaustedError as error:
                logger.warning("not enough memory for a batch")
                raise NotReadyError("not enough memory: try a smaller batch_size") from error

    @contextlib.contextmanager
    def _mlflow_run(
        self, kind: str, batch: Batch, adapter: AdapterSummary, other: AdapterSummary | None = None
    ) -> Iterator[Any]:
        """A new run that is active in this thread. It is marked as failed after an error."""
        settings = self.settings
        tags = {
            "adapter_name": self.registry.adapter_name(adapter.name, adapter.version),
            "adapter": _label(adapter),
            "compared_with": "frozen encoder" if other is None else _label(other),
            "encoder_sha": adapter.encoder_sha,
            "condition": batch.condition.name,
            "dataset_id": batch.condition.dataset_id,
            "split": batch.split,
            "windows": json.dumps(batch.indices),
            "git_commit": settings.git_sha,
            "git_dirty": str(settings.git_dirty).lower(),
            "request_id": request_id.get() or "",
        }
        with mlflow_errors():
            tracking.connect(settings.tracking_uri)
            with mlflow.start_run(
                experiment_id=self.registry.experiment_id(settings.probe_experiment),
                run_name=f"{kind}-{adapter.name}-{batch.condition.name}",
                tags=tags,
            ) as run:
                yield run

    def _write(self, files: Mapping[str, Any], name: str) -> dict[str, Path]:
        paths = write_artifacts(files, self.settings.artifact_dir / name)
        self._prune()
        return paths

    def _prune(self) -> None:
        """Delete the oldest results, so that the disk does not fill up."""
        folders = [f for f in self.settings.artifact_dir.iterdir() if re.match(RESULT_ID, f.name)]
        folders.sort(key=lambda folder: folder.stat().st_mtime)
        for folder in folders[: -self.settings.kept_results]:
            shutil.rmtree(folder, ignore_errors=True)


def summarize(a: str, b: str, condition: str, result: Mapping[str, Any]) -> str:
    """The comparison of two adapters in a few sentences."""
    metrics, sentences = result["metrics"], []
    if cka := metrics.get("cka"):
        high, low = max(cka, key=cka.__getitem__), min(cka, key=cka.__getitem__)
        sentences.append(
            f"Adapters {a} and {b} on condition {condition}: most similar at {high} "
            f"(CKA={cka[high]:.3f}), most divergent at {low} (CKA={cka[low]:.3f})."
        )
    else:
        sentences.append(f"Adapters {a} and {b} on condition {condition}.")
    if distances := metrics.get("procrustes_relative"):
        far = max(distances, key=distances.__getitem__)
        sentences.append(
            f"The Procrustes distance is largest at {far}, with {distances[far]:.3f} of the "
            "spread of the activations."
        )
    if "delta_similarity" in metrics:
        modules = [v for k, v in metrics["delta_similarity"].items() if k != "overall"]
        sentences.append(
            f"Delta similarity ranges from {min(modules):.3f} to {max(modules):.3f}."
            if modules
            else "Delta similarity is undefined: no layer is changed by both adapters."
        )
    if probe := metrics.get("linear_probe"):
        best = {side: max(v for k, v in probe.items() if k.startswith(f"{side}/")) for side in "ab"}
        sentences.append(
            f"A linear probe reaches an accuracy of {best['a']:.3f} for the first and "
            f"{best['b']:.3f} for the second adapter; chance is {probe['chance']:.3f}."
        )
    elif skipped := result["artifacts"].get("linear_probes_skipped.json"):
        sentences.append(f"The linear probe was skipped: {skipped['reason']}.")
    return " ".join(sentences)


def _inputs(batch: Batch) -> dict[str, Any]:
    return {name: values for name, values in batch.windows.items() if name != "label"}


def _label(adapter: AdapterSummary) -> str:
    return f"{adapter.name}@{adapter.version}"


def _links(files: Iterable[Path]) -> dict[str, str]:
    return {file.name: f"{RESULT_URL}/{file.parent.name}/{file.name}" for file in files}
