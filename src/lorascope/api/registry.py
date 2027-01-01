"""Reads adapters, aliases, runs and artifacts from MLflow."""

import contextlib
import functools
import hashlib
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from requests.exceptions import RequestException

from lorascope.api.cache import LRUCache, TTLCache
from lorascope.api.errors import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    NotReadyError,
    TooLargeError,
    UpstreamError,
)
from lorascope.api.schemas import (
    NAME_PATTERN,
    AdapterSummary,
    ArtifactResponse,
    ProbeMetricsResponse,
    RunSummary,
)
from lorascope.lora import LoRAAdapter
from lorascope.lora.adapter import METADATA_FILE
from lorascope.training import tracking

logger = logging.getLogger(__name__)

PROBE_METRICS, PROBE_ARTIFACTS = "probe/", "probes"
CONTENT_TYPES = {
    ".npy": "application/x-npy",
    ".npz": "application/x-npz",
    ".pkl": "application/octet-stream",
    ".json": "application/json",
    ".yaml": "application/yaml",
    ".md": "text/markdown",
}


@contextlib.contextmanager
def mlflow_errors(missing: str = "MLflow does not have this") -> Iterator[None]:
    """Turn MLflow's errors into those of the API. The original ones are logged, because they
    can name files and addresses of the server."""
    try:
        yield
    except MlflowException as error:
        code = error.error_code
        if code == "RESOURCE_DOES_NOT_EXIST":
            raise NotFoundError(missing) from error
        if code == "RESOURCE_ALREADY_EXISTS":
            raise ConflictError("MLflow already has this") from error
        if code == "INVALID_PARAMETER_VALUE":
            raise InvalidRequestError(f"MLflow rejects this: {error.message}") from error
        logger.warning("MLflow failed: %s", error)
        if code == "TEMPORARILY_UNAVAILABLE" or isinstance(error.__context__, RequestException):
            raise NotReadyError("MLflow cannot be reached") from error
        raise UpstreamError("MLflow failed to answer") from error
    except RequestException as error:
        logger.warning("MLflow cannot be reached: %s", error)
        raise NotReadyError("MLflow cannot be reached") from error


def content_type(path: str) -> str:
    """The type of a file, by the end of its name."""
    suffix = Path(path).suffix.lower()
    return CONTENT_TYPES.get(suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream"


class AdapterRegistryClient:
    """The parts of MLflow that the API needs. It reads descriptions, never adapter weights.

    Names, versions and aliases are kept for ``ttl_s`` seconds. ``set_alias`` forgets them, so
    only a change that is made elsewhere can take that long to be seen.

    ``latest`` always means the alias ``latest_alias``. MLflow reserves the name ``latest``
    for the highest version number, which would make it impossible to promote an older one.
    """

    def __init__(
        self,
        tracking_uri: str,
        *,
        latest_alias: str = "newest",
        ttl_s: float = 60,
        download_dir: Path = Path("outputs/api-adapter-cache"),
        max_artifact_mb: int = 50,
    ) -> None:
        # MLflow's defaults would keep a request waiting for minutes if its server is down.
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        tracking.connect(tracking_uri)
        self.tracking_uri = tracking_uri
        self.latest_alias = latest_alias
        self.download_dir = download_dir
        self.max_artifact_mb = max_artifact_mb
        self._metadata: TTLCache[tuple[str, ...], Any] = TTLCache(ttl_s)
        # What belongs to a version never changes.
        self._folders: LRUCache[tuple[str, str], Path] = LRUCache(1000)
        self._descriptions: LRUCache[tuple[str, str], dict[str, Any]] = LRUCache(1000)
        self._files: LRUCache[tuple[str, str, int], Path] = LRUCache(
            32, lambda key, path: shutil.rmtree(path.parent, ignore_errors=True)
        )
        self._files_lock = threading.Lock()

    @functools.cached_property
    def client(self) -> MlflowClient:
        # Created late, because a database that is down would already fail here.
        return MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)

    def check(self) -> None:
        """``NotReadyError`` or ``UpstreamError`` if MLflow does not answer."""
        with mlflow_errors():
            self.client.search_experiments(max_results=1)

    # Adapters

    def list_adapters(self) -> list[AdapterSummary]:
        """Every adapter in the version that ``latest`` stands for, or else its highest one.

        Registered models that are not adapters are left out.
        """

        def load() -> list[str]:
            with mlflow_errors():
                models = _all_pages(self.client.search_registered_models)
            return sorted(m.name for m in models if re.fullmatch(NAME_PATTERN, m.name))

        found = []
        for name in self._metadata.get(("names",), load):
            versions = self._versions(name)
            if not versions:
                continue
            version = self._aliases(name).get(self.latest_alias, str(versions[0].version))
            with contextlib.suppress(NotFoundError, UpstreamError):  # logged where it happened
                found.append(self.get_adapter(name, version=version))
        return found

    def get_adapter(
        self, name: str, version: str | None = None, alias: str | None = None
    ) -> AdapterSummary:
        """One version of an adapter. Without a version or an alias, the alias is ``latest``."""
        if version is None:
            version = self._version_of_alias(name, alias or "latest")
        return self._summary(name, version)

    def list_versions(self, name: str) -> list[AdapterSummary]:
        """All versions, the newest first."""
        versions = self._versions(name)
        if not versions:
            self._aliases(name)  # NotFoundError if there is no such model
        return [self._summary(name, str(entry.version)) for entry in versions]

    def set_alias(self, name: str, version: str, alias: str) -> AdapterSummary:
        """Point an alias to a version, and return that version."""
        self.get_adapter(name, version=version)
        with mlflow_errors(f"there is no adapter {name}@{version}"):
            self.client.set_registered_model_alias(name, self._alias(alias), version)
        self._metadata.clear()
        logger.info("alias %s of %s now points to version %s", self._alias(alias), name, version)
        return self.get_adapter(name, version=version)

    def get_adapter_dir(self, name: str, version: str) -> Path:
        """The folder with the adapter's files. They are downloaded once, or used where they
        are if MLflow keeps them on this machine."""

        def load() -> Path:
            with mlflow_errors(f"there is no adapter {name}@{version}"):
                source = str(self.client.get_model_version_download_uri(name, version))
            url = urlparse(source)
            if url.scheme in ("", "file"):
                folder = Path(unquote(url.path))
            else:
                # The address is part of the name, because another store can have the same
                # adapter name and version.
                digest = hashlib.sha256(source.encode()).hexdigest()[:12]
                folder = self.download_dir / f"{name}@{version}-{digest}"
                if not folder.exists():
                    self._download(source, folder)
            if not folder.is_dir():
                logger.warning("the files of %s@%s are missing: %s", name, version, source)
                raise UpstreamError(f"MLflow has lost the files of {name}@{version}")
            return folder

        return self._folders.get((name, version), load)

    def load_adapter(self, name: str, version: str) -> LoRAAdapter:
        """The adapter with its weights, which are not kept here."""
        return LoRAAdapter.load(self.get_adapter_dir(name, version))

    def _download(self, source: str, folder: Path) -> None:
        self.download_dir.mkdir(parents=True, exist_ok=True)
        # Renamed when it is complete, so that an interrupted download leaves nothing behind
        # that looks like an adapter.
        with tempfile.TemporaryDirectory(dir=self.download_dir) as temporary:
            with mlflow_errors("MLflow does not have the adapter's files"):
                path = mlflow.artifacts.download_artifacts(
                    artifact_uri=source, dst_path=temporary, tracking_uri=self.tracking_uri
                )
            Path(path).rename(folder)

    def _alias(self, alias: str) -> str:
        return self.latest_alias if alias.lower() == "latest" else alias

    def _version_of_alias(self, name: str, alias: str) -> str:
        actual = self._alias(alias)

        def load() -> str:
            aliases = self._aliases(name)  # NotFoundError if there is no such model
            try:
                with mlflow_errors():
                    return str(self.client.get_model_version_by_alias(name, actual).version)
            except (NotFoundError, InvalidRequestError) as error:
                raise NotFoundError(
                    f"adapter {name!r} has no alias {alias!r}", aliases=sorted(aliases)
                ) from error

        return str(self._metadata.get(("alias", name, actual), load))

    def _aliases(self, name: str) -> dict[str, str]:
        """The version of every alias."""

        def load() -> dict[str, str]:
            with mlflow_errors(f"there is no adapter {name!r}"):
                aliases = self.client.get_registered_model(name).aliases
            return {alias: str(version) for alias, version in aliases.items()}

        aliases: dict[str, str] = self._metadata.get(("aliases", name), load)
        return aliases

    def _versions(self, name: str) -> list[Any]:
        def load() -> list[Any]:
            with mlflow_errors():
                found = _all_pages(self.client.search_model_versions, f"name='{name}'")
            return sorted(found, key=lambda entry: int(entry.version), reverse=True)

        versions: list[Any] = self._metadata.get(("versions", name), load)
        return versions

    def _summary(self, name: str, version: str) -> AdapterSummary:
        aliases = self._aliases(name)

        def load() -> Any:
            with mlflow_errors(f"adapter {name!r} has no version {version}"):
                return self.client.get_model_version(name, version)

        entry = self._metadata.get(("version", name, version), load)
        adapter = self._description(name, version)
        shapes = [shape for matrices in adapter["modules"].values() for shape in matrices.values()]
        params = sum(math.prod(shape) for shape in shapes)
        return AdapterSummary(
            name=name,
            version=version,
            aliases=sorted(alias for alias, target in aliases.items() if target == version),
            registered_at=_time(entry.creation_timestamp),
            run_id=entry.run_id or None,
            encoder_sha=adapter["encoder_sha"],
            encoder_repo_sha=adapter["encoder_repo_sha"],
            modality=adapter["modality"],
            rank=adapter["config"]["rank"],
            alpha=adapter["config"]["alpha"],
            total_params=params,
            byte_size=4 * params,  # an adapter only holds float32
            config_hash=adapter["training_metadata"].get("config_hash"),
            tags=dict(entry.tags),
        )

    def _description(self, name: str, version: str) -> dict[str, Any]:
        """The content of ``adapter.json``."""

        def load() -> dict[str, Any]:
            file = self.get_adapter_dir(name, version) / METADATA_FILE
            if not file.is_file():
                logger.info("%s@%s is not a LoRAscope adapter", name, version)
                raise NotFoundError(f"{name}@{version} is not a LoRAscope adapter")
            values: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
            return values

        return self._descriptions.get((name, version), load)

    def adapter_name(self, name: str, version: str) -> str:
        """The adapter's own name, which its runs have as the tag ``adapter_name``. The
        registered model usually has another one."""
        return str(self._description(name, version)["name"])

    # Runs

    def experiment_id(self, name: str) -> str:
        """The ID of an experiment, which is created if it does not exist.

        ``mlflow.set_experiment`` would also make it the default of the whole process.
        """
        with mlflow_errors():
            experiment = self.client.get_experiment_by_name(name)
            return str(
                experiment.experiment_id if experiment else self.client.create_experiment(name)
            )

    def get_run(self, run_id: str) -> RunSummary:
        with mlflow_errors(f"there is no run {run_id}"):
            return _run_summary(self.client.get_run(run_id))

    def list_runs_for_adapter(self, name: str) -> list[RunSummary]:
        """The runs that trained a version of the adapter or probed it, the newest first."""
        versions = self.list_versions(name)
        names = sorted({self.adapter_name(name, entry.version) for entry in versions})
        runs: dict[str, Any] = {}
        with mlflow_errors():
            experiments = [e.experiment_id for e in _all_pages(self.client.search_experiments)]
            for own_name in names:
                found = _all_pages(
                    functools.partial(self.client.search_runs, experiments),
                    f"tags.adapter_name = '{own_name}'",
                )
                runs |= {run.info.run_id: run for run in found}
        newest_first = sorted(runs.values(), key=lambda run: -run.info.start_time)
        return [_run_summary(run) for run in newest_first]

    def get_probe_metrics(self, run_id: str) -> ProbeMetricsResponse:
        """The last values and the history of a run's probe metrics, and its probe files."""
        with mlflow_errors(f"there is no run {run_id}"):
            metrics = self.client.get_run(run_id).data.metrics
            names = sorted(name for name in metrics if name.startswith(PROBE_METRICS))
            history = {name: self.client.get_metric_history(run_id, name) for name in names}
        return ProbeMetricsResponse(
            run_id=run_id,
            probe_metrics=_finite({name: metrics[name] for name in names}),
            step_series={
                name: sorted((e.step, e.value) for e in entries if math.isfinite(e.value))
                for name, entries in history.items()
            },
            artifact_paths=[file.path for file in self.list_artifacts(run_id)],
        )

    def list_artifacts(self, run_id: str, *, probes_only: bool = True) -> list[ArtifactResponse]:
        """The files of a run, including those in folders."""
        with mlflow_errors(f"there is no run {run_id}"):
            self.client.get_run(run_id)
            files = list(self._walk(run_id, PROBE_ARTIFACTS if probes_only else None))
        return [
            ArtifactResponse(
                run_id=run_id,
                path=file.path,
                content_type=content_type(file.path),
                size_bytes=file.file_size or 0,
                download_url=f"/runs/{run_id}/artifacts/{quote(file.path)}",
            )
            for file in files
        ]

    def _walk(self, run_id: str, folder: str | None) -> Iterator[Any]:
        for entry in self.client.list_artifacts(run_id, folder):
            if entry.is_dir:
                yield from self._walk(run_id, entry.path)
            else:
                yield entry

    def read_artifact(self, run_id: str, path: str) -> bytes:
        """The content of one file. The last few files are kept on disk."""
        *folders, name = path.split("/")
        if "\\" in path or {"", ".", ".."} & {*folders, name}:
            raise InvalidRequestError("this is not the path of an artifact")
        missing = f"run {run_id} has no artifact {path!r}"
        with mlflow_errors(missing):
            files = self.client.list_artifacts(run_id, "/".join(folders) or None)
        file = next((file for file in files if file.path == path and not file.is_dir), None)
        if file is None:
            raise NotFoundError(missing)
        size = file.file_size or 0
        if size > self.max_artifact_mb * 1_000_000:
            raise TooLargeError(
                f"{path} is larger than {self.max_artifact_mb} MB: get it from MLflow directly",
                run_id=run_id,
                path=path,
                size_bytes=size,
            )

        def load() -> Path:
            folder = tempfile.mkdtemp(prefix="lorascope-artifact-")
            with mlflow_errors(missing):
                return Path(self.client.download_artifacts(run_id, path, folder))

        # A file must not be evicted, which deletes it, before it has been read.
        with self._files_lock:
            return self._files.get((run_id, path, size), load).read_bytes()

    def close(self) -> None:
        """Delete the downloaded artifacts, but not the adapters."""
        with self._files_lock:
            self._files.clear()


def _all_pages(search: Any, filter_string: str | None = None) -> list[Any]:
    found, token = [], None
    while True:
        page = search(filter_string=filter_string, page_token=token)
        found += page
        token = page.token
        if not token:
            return found


def _time(milliseconds: int) -> datetime:
    return datetime.fromtimestamp(milliseconds / 1000, UTC)


def _finite(values: dict[str, float]) -> dict[str, float]:
    """Without infinities and NaN, which JSON does not have."""
    return {name: value for name, value in values.items() if math.isfinite(value)}


def _run_summary(run: Any) -> RunSummary:
    info, data = run.info, run.data
    return RunSummary(
        run_id=info.run_id,
        experiment_id=info.experiment_id,
        run_name=info.run_name,
        status=info.status,
        start_time=_time(info.start_time),
        end_time=_time(info.end_time) if info.end_time else None,
        metrics=_finite(
            {k: v for k, v in data.metrics.items() if k.startswith((PROBE_METRICS, "final_"))}
        ),
        # MLflow's own tags have the user's login name and the paths of files.
        tags={k: v for k, v in data.tags.items() if not k.startswith("mlflow.")},
    )
