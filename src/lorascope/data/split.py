"""Divides the subjects of a condition into training, validation and test sets.

A subject's windows always stay together. Nearby windows of one person are so alike that a
model could otherwise score well on the test set by recognising people.
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lorascope.data.config import SPLITS, ConditionConfig, SplitSettings, condition_from_args
from lorascope.data.preprocess import INDEX

#: How many random divisions are compared by their label shares.
CANDIDATES = 1000

LabelCounts = Mapping[str, int]


def split_sizes(n_subjects: int, settings: SplitSettings) -> tuple[int, int, int]:
    """Subjects per set: at least one each, and the rest of the rounding goes to training."""
    val, test = (max(1, round(n_subjects * share)) for share in (settings.val, settings.test))
    if n_subjects - val - test < 1:
        raise ValueError(f"{n_subjects} subjects are too few for three sets")
    return n_subjects - val - test, val, test


def label_imbalance(groups: Sequence[LabelCounts]) -> float:
    """The largest difference between a label's share in one set and its share overall."""
    counts = [Counter(group) for group in groups]
    total = sum(counts, Counter[str]())
    return max(
        abs(group[label] / group.total() - total[label] / total.total())
        for group in counts
        for label in total
    )


def split_subjects(
    labels: Mapping[str, LabelCounts], settings: SplitSettings
) -> dict[str, list[str]]:
    """Assign each subject to one set, given the number of windows it has of each label.

    Of many divisions drawn with the configured seed, the one whose label shares differ
    least between the sets is taken, and the first one drawn if several are equal.
    """
    subjects = sorted(labels)
    train, val, _ = split_sizes(len(subjects), settings)
    rng = np.random.default_rng(settings.seed)
    best: tuple[float, dict[str, list[str]]] | None = None
    for _ in range(CANDIDATES):
        order = [subjects[i] for i in rng.permutation(len(subjects))]
        parts = (order[:train], order[train : train + val], order[train + val :])
        groups = [sum((Counter(labels[s]) for s in part), Counter[str]()) for part in parts]
        imbalance = round(label_imbalance(groups), 9)
        if best is None or imbalance < best[0]:
            best = imbalance, {name: sorted(p) for name, p in zip(SPLITS, parts, strict=True)}
    assert best is not None
    if best[0] > settings.label_tolerance:
        raise ValueError(f"label shares differ by {best[0]:.3f} even in the best division")
    return best[1]


def window_ranges(index: Sequence[Mapping[str, Any]], subjects: Sequence[str]) -> list[list[int]]:
    """The ``[start, stop)`` window numbers of ``subjects``, joined where they touch.

    Windows are numbered through the whole condition, in the order of the index.
    """
    ranges: list[list[int]] = []
    start = 0
    for recording in index:
        stop = start + recording["windows"]
        if recording["subject"] in subjects:
            if ranges and ranges[-1][1] == start:
                ranges[-1][1] = stop
            else:
                ranges.append([start, stop])
        start = stop
    return ranges


def make_splits(config: ConditionConfig, index: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What ``data/splits/<condition>.json`` holds."""
    labels: dict[str, Counter[str]] = {}
    for recording in index:
        labels.setdefault(recording["subject"], Counter()).update(recording["labels"])
    if set(labels) != set(config.subjects):
        raise ValueError(f"expected {sorted(config.subjects)}, got data of {sorted(labels)}")

    splits = {}
    for name, subjects in split_subjects(labels, config.split).items():
        counts = sum((labels[subject] for subject in subjects), Counter[str]())
        splits[name] = {
            "subjects": subjects,
            "num_windows": counts.total(),
            "label_counts": dict(sorted(counts.items())),
            "window_ranges": window_ranges(index, subjects),
        }
    return {"condition": config.name, "settings": config.split.model_dump(), "splits": splits}


def main() -> None:
    config = condition_from_args("Divide the subjects of one condition into three sets.")
    index = json.loads((config.interim_dir / INDEX).read_text(encoding="utf-8"))["recordings"]
    config.splits_file.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(make_splits(config, index), indent=2)
    Path(config.splits_file).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
