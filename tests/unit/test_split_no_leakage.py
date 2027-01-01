"""How people are assigned to the splits. The splits of the real corpus are in test_corpus.py."""

import pytest

from lorascope.data.config import SplitSettings
from lorascope.data.split import split_sizes, split_subjects, window_ranges

pytestmark = pytest.mark.unit

SETTINGS = SplitSettings(
    method="subject", train=0.7, val=0.15, test=0.15, seed=42, label_tolerance=0.1
)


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
