"""The corpus that DVC tracks: its manifest describes the files, and no person is in two splits."""

import json
from collections import Counter

import numpy as np
import pytest

from lorascope.data import validate_files
from lorascope.data.config import SPLITS
from lorascope.data.split import label_imbalance
from tests import data_tools

pytestmark = pytest.mark.integration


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


def columns(name: str, *arrays: str) -> dict[str, dict[str, np.ndarray]]:
    return {
        split: {a: data_tools.read_array(data_tools.tensor_file(name, split), a) for a in arrays}
        for split in SPLITS
    }


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_no_subject_in_two_splits(name):
    data = columns(name, "subject_ids", "recording_ids")
    subjects = [set(data[split]["subject_ids"].tolist()) for split in SPLITS]
    assert all(subjects)
    assert sum(map(len, subjects)) == len(set.union(*subjects))
    assert set.union(*subjects) == set(data_tools.config_of(name).subjects)
    # The file name of a recording holds the subject too, so the two must agree.
    for split in SPLITS:
        ids = zip(data[split]["subject_ids"], data[split]["recording_ids"], strict=True)
        assert all(recording.startswith(f"sub-{subject}_") for subject, recording in set(ids))


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_every_window_is_in_one_split_and_in_order(name):
    data = columns(name, "window_ids")
    ids = [data[split]["window_ids"] for split in SPLITS]
    assert all((np.diff(part) > 0).all() for part in ids)
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(sum(map(len, ids))))


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_label_shares_are_similar(name):
    data = columns(name, "labels", "label_names")
    groups = [Counter(data[s]["label_names"][data[s]["labels"]].tolist()) for s in SPLITS]
    assert label_imbalance(groups) <= data_tools.config_of(name).split.label_tolerance


@pytest.mark.parametrize("name", data_tools.CONFIGS)
def test_split_file_matches_manifest_and_tensors(name):
    condition = data_tools.described(name)
    path = data_tools.require(data_tools.ROOT / data_tools.config_of(name).splits_file)
    written = json.loads(path.read_text())
    recorded = {split: part.model_dump(mode="json") for split, part in condition.splits.items()}
    assert written["splits"] == recorded
    assert written["settings"] == condition.split_settings
    for split, arrays in columns(name, "window_ids", "subject_ids").items():
        ranges = [np.arange(start, stop) for start, stop in recorded[split]["window_ranges"]]
        np.testing.assert_array_equal(arrays["window_ids"], np.concatenate(ranges))
        assert sorted(set(arrays["subject_ids"].tolist())) == recorded[split]["subjects"]
