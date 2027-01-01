"""``data/manifest.json`` has the documented form and describes the files that exist."""

import copy
import json

import pytest
from pydantic import ValidationError

from lorascope.data import CorpusManifest, validate_files
from lorascope.data.config import SPLITS
from tests import data_tools

pytestmark = pytest.mark.unit


def test_manifest_describes_every_condition():
    manifest = data_tools.corpus()
    assert {condition.name for condition in manifest.conditions} == set(data_tools.CONFIGS)
    for condition in manifest.conditions:
        assert all(condition.splits[split].num_windows > 0 for split in SPLITS)
        assert sum(part.num_windows for part in condition.splits.values()) == condition.num_windows


def test_files_exist_and_are_the_described_ones():
    validate_files(data_tools.corpus(), data_tools.ROOT)


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_manifest_repeats_the_configuration(name):
    settings = data_tools.config_of(name).model_dump(mode="json")
    entry = data_tools.described(name).model_dump(mode="json")
    same = ("dataset_id", "dataset_version", "licence", "modality", "population", "subjects")
    for key in (*same, "sampling_rate", "window_len_sec", "windows", "preprocessing"):
        assert entry[key] == settings[key], key
    assert entry["split_settings"] == settings["split"]
    assert entry["task"] == settings["include_tasks"]


# The rest needs no data.


def test_small_manifest_is_valid():
    CorpusManifest.model_validate_json(json.dumps(data_tools.small_manifest()))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("splits", "val", "subjects"), ["1"], "more than one split"),
        (("splits", "val", "subjects"), ["9"], "exactly the condition's subjects"),
        (("splits", "val", "window_ranges"), [[1, 3]], "every window exactly once"),
        (("splits", "val", "num_windows"), 0, "greater than 0"),
        (("splits", "val", "label_counts"), {"rest": 1}, "add up"),
        (("files", "test", "input_shape"), [2, 5, 200], "expected"),
        (("dtype",), "float64", "float32"),
        (("unknown",), 1, "Extra inputs"),
    ],
)
def test_faulty_manifest_is_rejected(path, value, message):
    manifest = copy.deepcopy(data_tools.small_manifest())
    target = manifest["conditions"][0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError, match=message):
        CorpusManifest.model_validate_json(json.dumps(manifest))


def test_missing_file_is_reported(tmp_path):
    manifest = CorpusManifest.model_validate_json(json.dumps(data_tools.small_manifest()))
    with pytest.raises(ValueError, match="missing"):
        validate_files(manifest, tmp_path)
    (tmp_path / "train.npz").write_bytes(b"1")
    with pytest.raises(ValueError, match="not the file"):
        validate_files(manifest, tmp_path)
