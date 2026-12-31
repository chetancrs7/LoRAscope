"""Finds the tensors that the data pipeline wrote, for the tests that need them.

They are not in Git. Without them these tests are skipped, unless ``LORASCOPE_REQUIRE``
contains "data": then they fail. ``make data-all`` creates them.
"""

import functools
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from lorascope.data import ConditionConfig, ConditionManifest, CorpusManifest
from lorascope.data.config import SPLITS, load_condition
from lorascope.data.manifest import MANIFEST, load_manifest
from tests.parity_tools import missing

ROOT = Path(__file__).parents[1]
CONFIGS = {path.stem: path for path in sorted((ROOT / "configs/data").glob("*.yaml"))}
FILES = [(name, split) for name in CONFIGS for split in SPLITS]


def config_of(name: str) -> ConditionConfig:
    return load_condition(CONFIGS[name])


def require(path: Path) -> Path:
    if not path.exists():
        missing("data", f"no {path.relative_to(ROOT)}: run `make data-all`")
    return path


@functools.cache
def corpus() -> CorpusManifest:
    return load_manifest(require(ROOT / MANIFEST))


def described(name: str) -> ConditionManifest:
    """The manifest's entry for one condition."""
    return {condition.name: condition for condition in corpus().conditions}[name]


def tensor_file(name: str, split: str) -> Path:
    return require(ROOT / described(name).files[split].path)


def read_array(path: Path, name: str) -> np.ndarray:
    with np.load(path) as file:
        return file[name]


def first_rows(path: Path, name: str, count: int) -> np.ndarray:
    """The first rows of one array, without unpacking the rest of a large file."""
    with zipfile.ZipFile(path) as archive, archive.open(f"{name}.npy") as file:
        assert np.lib.format.read_magic(file) == (1, 0)
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(file)
        assert not fortran_order
        count = min(count, shape[0])
        data = file.read(count * int(np.prod(shape[1:])) * dtype.itemsize)
    return np.frombuffer(data, dtype).reshape(count, *shape[1:])


def batch(name: str, split: str, count: int) -> dict[str, Any]:
    """The first windows of a split, as the encoder's inputs."""
    path = tensor_file(name, split)
    return {
        "x": first_rows(path, "inputs", count),
        "channel_positions": first_rows(path, "channel_positions", count),
    }
