"""Describes the corpus in ``data/manifest.json``, and checks it against the files.

``python -m lorascope.data.manifest --configs configs/data/*.yaml`` writes the manifest, and
``--validate`` checks it: its form, the split rules, and every file's size, hash and shape.
"""

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import math
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import IO, Annotated, Any, Literal, Self

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import AwareDatetime, Field, model_validator

from lorascope.data.config import SPLITS, Modality, StrictModel, load_condition

MANIFEST = Path("data/manifest.json")
#: The stages whose results the manifest describes.
UPSTREAM = ("download", "preprocess", "split", "tensorize")

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
SplitName = Literal["train", "val", "test"]


class SplitManifest(StrictModel):
    subjects: Annotated[tuple[str, ...], Field(min_length=1)]
    num_windows: Annotated[int, Field(gt=0)]
    label_counts: dict[str, int]
    window_ranges: tuple[tuple[int, int], ...]  # [start, stop) of window_ids

    @model_validator(mode="after")
    def _counts_agree(self) -> Self:
        in_ranges = sum(stop - start for start, stop in self.window_ranges)
        if not self.num_windows == in_ranges == sum(self.label_counts.values()):
            raise ValueError("the window ranges and label counts do not add up to num_windows")
        return self


class FileManifest(StrictModel):
    path: str
    sha256: Sha256
    size_bytes: Annotated[int, Field(gt=0)]
    input_shape: tuple[int, int, int]  # windows, channels, samples


class ConditionManifest(StrictModel):
    """One condition, with the exact settings that produced it."""

    name: str
    description: str
    dataset_id: str
    dataset_version: str
    modality: Modality
    task: tuple[str, ...]
    population: str
    subjects: tuple[str, ...]
    num_windows: int
    splits: dict[SplitName, SplitManifest]
    files: dict[SplitName, FileManifest]
    #: Batch (any), channels, samples: the axes that the encoder expects.
    encoder_input_shape: tuple[None, int, int]
    channel_position_shape: tuple[None, int, int]
    dtype: Literal["float32"]
    sampling_rate: float
    window_len_sec: float
    preprocessing: dict[str, Any]
    windows: list[dict[str, Any]]
    split_settings: dict[str, Any]
    licence: str

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if set(self.splits) != set(SPLITS) or set(self.files) != set(SPLITS):
            raise ValueError("a condition needs train, val and test")
        members = [subject for split in self.splits.values() for subject in split.subjects]
        if len(members) != len(set(members)):
            raise ValueError("a subject is in more than one split")
        if set(members) != set(self.subjects):
            raise ValueError("the splits do not hold exactly the condition's subjects")
        ids = sorted(r for split in self.splits.values() for r in split.window_ranges)
        ends = [0, *(stop for _, stop in ids)]
        if [start for start, _ in ids] != ends[:-1] or ends[-1] != self.num_windows:
            raise ValueError("the splits do not cover every window exactly once")
        for name, file in self.files.items():
            expected = (self.splits[name].num_windows, *self.encoder_input_shape[1:])
            if file.input_shape != expected:
                raise ValueError(f"{name}: shape {file.input_shape}, expected {expected}")
        return self


class CorpusManifest(StrictModel):
    version: Literal["1.0"]
    generated_at: AwareDatetime
    dvc_pipeline_hash: Sha256
    software: dict[str, str]  # versions of the packages that compute the numbers
    conditions: Annotated[tuple[ConditionManifest, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _names_differ(self) -> Self:
        names = [condition.name for condition in self.conditions]
        if len(names) != len(set(names)):
            raise ValueError("two conditions have the same name")
        return self


def _read_header(file: IO[bytes]) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    """Shape, whether the order is Fortran's, and type. The values follow in ``file``."""
    read = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }[np.lib.format.read_magic(file)]
    return read(file)


def array_header(path: str | Path, name: str) -> tuple[tuple[int, ...], np.dtype[Any]]:
    """The shape and type of one array in an ``.npz`` file, without reading its values."""
    with zipfile.ZipFile(path) as archive, archive.open(f"{name}.npy") as file:
        shape, _, dtype = _read_header(file)
    return shape, dtype


def read_rows(path: str | Path, name: str, rows: Sequence[int]) -> npt.NDArray[Any]:
    """Some rows of one array in an ``.npz`` file, by ascending index.

    Only these rows are ever in memory, so a few windows of a large file cost little.
    """
    with zipfile.ZipFile(path) as archive, archive.open(f"{name}.npy") as file:
        shape, fortran_order, dtype = _read_header(file)
        if fortran_order or dtype.hasobject:
            raise ValueError(f"{name} in {path} is not a plain array in C order")
        if list(rows) != sorted(set(rows)) or not all(0 <= row < shape[0] for row in rows):
            raise ValueError(f"the rows must be ascending and from 0 to {shape[0] - 1}")
        start, size = file.tell(), dtype.itemsize * math.prod(shape[1:])
        parts = []
        for row in rows:
            file.seek(start + row * size)
            parts.append(file.read(size))
    return np.frombuffer(b"".join(parts), dtype).reshape(len(rows), *shape[1:])


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def pipeline_hash(lock_file: str | Path = "dvc.lock") -> str:
    """A hash of what DVC recorded for the stages before this one: commands, settings, data.

    The manifest's own entry is left out, because it changes with the manifest.
    """
    stages = yaml.safe_load(Path(lock_file).read_text(encoding="utf-8"))["stages"]
    used = {name: entry for name, entry in stages.items() if name.split("@")[0] in UPSTREAM}
    return hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()


def describe_condition(config_path: str | Path) -> ConditionManifest:
    """Collect what the stages wrote for one condition."""
    config = load_condition(config_path)
    settings = config.model_dump(mode="json")
    splits = json.loads(config.splits_file.read_text(encoding="utf-8"))["splits"]
    files, shape, positions = {}, (0, 0, 0), (0, 0, 0)
    for name in SPLITS:
        path = config.processed_dir / config.file_name(name)
        (n, channels, samples), dtype = array_header(path, "inputs")
        if dtype != np.float32:
            raise ValueError(f"{path} holds {dtype}, not float32")
        shape = (n, channels, samples)
        (_, _, columns), _ = array_header(path, "channel_positions")
        positions = (n, channels, columns)
        files[name] = FileManifest(
            path=path.as_posix(),
            sha256=file_sha256(path),
            size_bytes=path.stat().st_size,
            input_shape=shape,
        )
    return ConditionManifest.model_validate(
        {
            **{key: settings[key] for key in ConditionManifest.model_fields if key in settings},
            "task": config.include_tasks,
            "num_windows": sum(split["num_windows"] for split in splits.values()),
            "splits": splits,
            "files": files,
            "encoder_input_shape": (None, *shape[1:]),
            "channel_position_shape": (None, *positions[1:]),
            "dtype": "float32",
            "split_settings": settings["split"],
        }
    )


def build_manifest(config_paths: Iterable[str | Path]) -> CorpusManifest:
    return CorpusManifest(
        version="1.0",
        generated_at=datetime.datetime.now(datetime.UTC).replace(microsecond=0),
        dvc_pipeline_hash=pipeline_hash(),
        software={name: importlib.metadata.version(name) for name in ("mne", "numpy", "scipy")},
        conditions=tuple(describe_condition(path) for path in sorted(map(str, config_paths))),
    )


def load_manifest(path: str | Path = MANIFEST) -> CorpusManifest:
    """Read the manifest. This checks its form, but not the files it names."""
    return CorpusManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def validate_files(manifest: CorpusManifest, root: str | Path = ".") -> None:
    """Raise ``ValueError`` if a file is missing, or is not the one the manifest describes."""
    for condition in manifest.conditions:
        for file in condition.files.values():
            path = Path(root, file.path)
            if not path.is_file():
                raise ValueError(f"{file.path} is missing")
            if path.stat().st_size != file.size_bytes or file_sha256(path) != file.sha256:
                raise ValueError(f"{file.path} is not the file that the manifest describes")
            if array_header(path, "inputs") != (file.input_shape, np.dtype(condition.dtype)):
                raise ValueError(f"{file.path} does not hold the described tensor")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write or check data/manifest.json.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--configs", nargs="+", type=Path, help="the conditions to describe")
    action.add_argument("--validate", action="store_true", help="check the manifest and files")
    args = parser.parse_args(argv)
    if args.configs:
        MANIFEST.write_text(
            build_manifest(args.configs).model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    manifest = load_manifest()
    validate_files(manifest)
    for condition in manifest.conditions:
        size = sum(file.size_bytes for file in condition.files.values()) / 1e6
        print(f"{condition.name}: {condition.num_windows} windows, {size:.0f} MB, valid")


if __name__ == "__main__":
    main()
