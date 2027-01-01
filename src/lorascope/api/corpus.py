"""Reads windows of the DVC-tracked corpus. No request can bring its own."""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lorascope.api.errors import InvalidRequestError, NotFoundError, NotReadyError
from lorascope.api.schemas import ConditionRef
from lorascope.data.manifest import (
    ConditionManifest,
    CorpusManifest,
    array_header,
    load_manifest,
    read_rows,
)


@dataclass(frozen=True)
class Batch:
    condition: ConditionManifest
    split: str
    indices: tuple[int, ...]
    #: ``x`` and ``channel_positions``, which the encoder takes, and ``label``.
    windows: dict[str, npt.NDArray[Any]]


class Corpus:
    """The conditions in the manifest, and their windows.

    The manifest is read again whenever its file changes.
    """

    def __init__(
        self, manifest_path: Path, data_root: Path, *, default_size: int = 8, max_size: int = 32
    ) -> None:
        self.manifest_path = manifest_path
        self.data_root = data_root
        self.default_size = default_size
        self.max_size = max_size
        self._manifest: tuple[tuple[int, int], CorpusManifest] | None = None
        self._lock = threading.Lock()

    def manifest(self) -> CorpusManifest:
        """``NotReadyError`` if the manifest is missing or not valid."""
        with self._lock:
            try:
                state = self.manifest_path.stat()
                key = state.st_mtime_ns, state.st_size
                if self._manifest is None or self._manifest[0] != key:
                    self._manifest = key, load_manifest(self.manifest_path)
            except FileNotFoundError as error:
                raise NotReadyError("the data manifest is not on this server") from error
            except ValueError as error:
                raise NotReadyError("the data manifest is not valid") from error
            return self._manifest[1]

    def condition(self, name: str) -> ConditionManifest:
        conditions = {condition.name: condition for condition in self.manifest().conditions}
        if name not in conditions:
            raise NotFoundError(f"there is no condition {name!r}", valid_conditions=[*conditions])
        return conditions[name]

    def choose(self, reference: ConditionRef) -> tuple[int, ...]:
        """The windows that a request means, in ascending order."""
        count = self.condition(reference.name).files[reference.split].input_shape[0]
        where = f"{reference.name}/{reference.split} has {count} windows"
        if reference.sample_indices is not None:
            chosen = sorted(reference.sample_indices)
            if chosen[-1] >= count:
                raise InvalidRequestError(f"{where}, so there is no window {chosen[-1]}")
        else:
            given = "batch_size" in reference.model_fields_set
            size = reference.batch_size if given else min(self.default_size, count)
            if size > count:
                raise InvalidRequestError(f"{where}, which is less than batch_size")
            rng = np.random.default_rng(reference.seed)
            chosen = sorted(rng.choice(count, size, replace=False).tolist())
        if len(chosen) > self.max_size:
            raise InvalidRequestError(f"this server allows at most {self.max_size} windows")
        return tuple(chosen)

    def load(self, reference: ConditionRef) -> Batch:
        """Read the windows that a request means, and nothing more, into memory."""
        condition, indices = self.condition(reference.name), self.choose(reference)
        file = condition.files[reference.split]
        # The manifest's paths start with the name of the folder that data_root replaces.
        path = self.data_root.joinpath(*Path(file.path).parts[1:])
        what = f"the recordings of {reference.name}/{reference.split}"
        if not path.is_file():
            raise NotReadyError(f"{what} are not on this server")
        if array_header(path, "inputs")[0] != file.input_shape:
            raise NotReadyError(f"{what} do not fit the data manifest")
        names = {"x": "inputs", "channel_positions": "channel_positions", "label": "labels"}
        windows = {key: read_rows(path, name, indices) for key, name in names.items()}
        return Batch(condition, reference.split, indices, windows)
