"""Cuts the preprocessed recordings into windows, one ``.npz`` file per condition and split.

``.npz`` and not TFRecord, because it needs no parsing code, opens anywhere NumPy does, and
gives the same bytes for the same arrays. The price is that a file is read into memory as a
whole, which is fine at a few hundred megabytes.
"""

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from lorascope.data.config import ConditionConfig, condition_from_args
from lorascope.data.preprocess import INDEX, Recording
from lorascope.encoder.input_layers import INVALID


@dataclasses.dataclass(frozen=True)
class WindowSet:
    """The windows of one split, in the order of the condition's index, never shuffled.

    ``inputs`` and ``channel_positions`` are the encoder's ``x`` and ``channel_positions``.
    Recordings with fewer channels are padded with silent channels that the encoder skips.
    """

    inputs: npt.NDArray[np.float32]  # (windows, channels, samples)
    channel_positions: npt.NDArray[np.float32]  # (windows, channels, columns)
    labels: npt.NDArray[np.int64]  # index into label_names
    label_names: npt.NDArray[np.str_]
    subject_ids: npt.NDArray[np.str_]
    recording_ids: npt.NDArray[np.str_]
    window_ids: npt.NDArray[np.int64]  # the window's number in the whole condition
    start_seconds: npt.NDArray[np.float64]  # in the recording


def load_recording(path: str | Path) -> Recording:
    """Read a file that the preprocessing stage wrote."""
    with np.load(path) as file:
        return Recording(
            signal=file["signal"],
            channel_positions=file["channel_positions"],
            channel_names=tuple(file["channel_names"].tolist()),
            window_starts=file["window_starts"],
            window_labels=tuple(file["window_labels"].tolist()),
        )


def label_names(config: ConditionConfig) -> list[str]:
    """All labels that the configuration can give, sorted."""
    names = set()
    for rule in config.windows:
        names |= {rule.label} if rule.label is not None else set((rule.event_labels or {}).values())
    return sorted(names)


def cut_windows(
    config: ConditionConfig,
    index: Sequence[Mapping[str, Any]],
    subjects: Sequence[str],
    interim_dir: str | Path,
) -> WindowSet:
    """All windows of ``subjects``."""
    chosen = [entry["subject"] in subjects for entry in index]
    total = sum(entry["windows"] for entry, use in zip(index, chosen, strict=True) if use)
    # The same number of channels in every split, so that all three have one input shape.
    channels = max(entry["channels"] for entry in index)
    length = config.window_samples
    names = label_names(config)

    inputs = np.zeros((total, channels, length), np.float32)
    positions: npt.NDArray[np.float32] | None = None
    labels: list[int] = []
    window_ids: list[int] = []
    subject_ids: list[str] = []
    recording_ids: list[str] = []
    starts: list[float] = []
    row, first_id = 0, 0
    for entry, use in zip(index, chosen, strict=True):
        if use:
            recording = load_recording(Path(interim_dir, f"{entry['recording']}.npz"))
            n_channels, columns = recording.channel_positions.shape
            count = len(recording.window_starts)
            if positions is None:
                positions = np.full((total, channels, columns), INVALID, np.float32)
            for i, start in enumerate(recording.window_starts):
                inputs[row + i, :n_channels] = recording.signal[:, start : start + length]
            positions[row : row + count, :n_channels] = recording.channel_positions
            labels += [names.index(label) for label in recording.window_labels]
            subject_ids += [entry["subject"]] * count
            recording_ids += [entry["recording"]] * count
            window_ids += range(first_id, first_id + count)
            starts += (recording.window_starts / config.sampling_rate).tolist()
            row += count
        first_id += entry["windows"]
    if positions is None:
        raise ValueError(f"no recordings of {sorted(subjects)}")
    return WindowSet(
        inputs=inputs,
        channel_positions=positions,
        labels=np.array(labels, np.int64),
        label_names=np.array(names),
        subject_ids=np.array(subject_ids),
        recording_ids=np.array(recording_ids),
        window_ids=np.array(window_ids, np.int64),
        start_seconds=np.array(starts, np.float64),
    )


def tensorize_condition(
    config: ConditionConfig,
    splits: Mapping[str, Mapping[str, Any]],
    interim_dir: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Write one file per split, and return their paths."""
    index = json.loads(Path(interim_dir, INDEX).read_text(encoding="utf-8"))["recordings"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    paths = []
    for name, split in splits.items():
        windows = cut_windows(config, index, split["subjects"], interim_dir)
        metadata = {
            "condition": config.name,
            "split": name,
            "modality": config.modality,
            "sampling_rate": config.sampling_rate,
            "window_len_sec": config.window_len_sec,
        }
        arrays = {field.name: getattr(windows, field.name) for field in dataclasses.fields(windows)}
        path = Path(output_dir, config.file_name(name))
        np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), **arrays)
        paths.append(path)
        print(f"{path}: {windows.inputs.shape}", flush=True)
    return paths


def main() -> None:
    config = condition_from_args("Write the tensors of one condition.")
    splits = json.loads(config.splits_file.read_text(encoding="utf-8"))["splits"]
    tensorize_condition(config, splits, config.interim_dir, config.processed_dir)


if __name__ == "__main__":
    main()
