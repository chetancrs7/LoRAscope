"""No person is in two splits, and the splits are the ones that the manifest records."""

import json
from collections import Counter

import numpy as np
import pytest

from lorascope.data.config import SPLITS, SplitSettings
from lorascope.data.split import label_imbalance, split_sizes, split_subjects, window_ranges
from tests import data_tools

pytestmark = pytest.mark.unit

SETTINGS = SplitSettings(
    method="subject", train=0.7, val=0.15, test=0.15, seed=42, label_tolerance=0.1
)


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


# The rest needs no data.


@pytest.mark.parametrize(
    ("subjects", "sizes"), [(3, (1, 1, 1)), (5, (3, 1, 1)), (10, (6, 2, 2)), (20, (14, 3, 3))]
)
def test_split_sizes(subjects, sizes):
    assert split_sizes(subjects, SETTINGS) == sizes


def test_too_few_subjects():
    with pytest.raises(ValueError, match="too few"):
        split_sizes(2, SETTINGS)


def test_split_depends_on_the_seed_only():
    labels = {f"{i:02}": {"rest": 10} for i in range(12)}
    first = split_subjects(labels, SETTINGS)
    assert first == split_subjects(dict(reversed(labels.items())), SETTINGS)
    others = [split_subjects(labels, SETTINGS.model_copy(update={"seed": s})) for s in range(5)]
    assert any(first != other for other in others)
    assert sorted(subject for part in first.values() for subject in part) == sorted(labels)


def test_unequal_subjects_are_balanced():
    # Half of the subjects have label a only. A split of 2, 2 and 2 can balance that.
    labels = {f"{i}": {"a" if i % 2 else "b": 10} for i in range(6)}
    settings = SETTINGS.model_copy(update={"train": 0.34, "val": 0.33, "test": 0.33})
    for seed in range(5):
        split = split_subjects(labels, settings.model_copy(update={"seed": seed}))
        assert all(sum(int(s) % 2 for s in part) == 1 for part in split.values())


def test_impossible_balance_is_an_error():
    labels = {"1": {"a": 10}, "2": {"b": 10}, "3": {"b": 10}}
    with pytest.raises(ValueError, match="label shares"):
        split_subjects(labels, SETTINGS)


def test_window_ranges():
    index = [{"subject": s, "windows": n} for s, n in [("1", 3), ("1", 2), ("2", 4), ("1", 1)]]
    assert window_ranges(index, ["1"]) == [[0, 5], [9, 10]]
    assert window_ranges(index, ["2"]) == [[5, 9]]
