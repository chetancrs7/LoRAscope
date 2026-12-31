"""The settings of one condition, read from ``configs/data/<name>.yaml``.

Every number that shapes the data comes from that file. The models have no numeric defaults,
so a setting that is missing there is an error and not a silent choice made in the code.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Modality = Literal["eeg", "meg", "ieeg", "fnirs"]
SPLITS = ("train", "val", "test")

Positive = Annotated[float, Field(gt=0)]


class StrictModel(BaseModel):
    """Rejects unknown fields, so that a misspelt setting cannot go unnoticed."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class WindowRule(StrictModel):
    """Where windows are cut in the recordings of one task, and how they are labelled.

    With ``label``, windows follow one another through the whole recording and all get that
    label. With ``event_column`` and ``event_labels``, windows start at the events of
    ``events.tsv`` whose value in that column is listed. An event marks a block of
    ``block_sec`` (by default one window long), which holds as many windows as fit.
    """

    task: str
    session: str | None = None
    label: str | None = None
    event_column: str | None = None
    event_labels: dict[str, str] | None = None
    block_sec: Positive | None = None
    stride_sec: Positive | None = None  # replaces the condition's stride
    offset_sec: float = 0.0  # from the start of the recording, or from the event

    @model_validator(mode="after")
    def _one_kind(self) -> Self:
        by_event = self.event_column is not None and self.event_labels is not None
        if by_event == (self.label is not None):
            raise ValueError("give either label, or event_column and event_labels")
        if self.block_sec is not None and not by_event:
            raise ValueError("block_sec needs event_column and event_labels")
        return self


class Preprocessing(StrictModel):
    """Steps that every modality has. ``clip`` applies after robust scaling per channel."""

    bandpass: tuple[Positive, Positive]
    notch_hz: tuple[Positive, ...]  # mains frequencies; their harmonics are removed too
    # Whether channels.tsv, whose order must be the recording's, may name channels differently
    rename_channels: bool
    drop_bads: bool  # channels that the dataset marks as bad
    drop_channels: tuple[str, ...]
    clip: Positive


class EegPreprocessing(Preprocessing):
    reference: Literal["average"] | None
    montage: str  # MNE's name for the template that gives the electrode positions


class MegPreprocessing(Preprocessing):
    gradient_compensation: Annotated[int, Field(ge=0, le=3)] | None  # CTF systems only


class IeegPreprocessing(Preprocessing):
    reference: Literal["average", "bipolar"] | None
    position_scale: Positive  # from metres to the encoder's unit


class FnirsPreprocessing(Preprocessing):
    min_distance_m: Positive  # source-detector pairs at or below this are dropped
    max_distance_m: Positive | None
    partial_pathlength_factor: Positive
    motion_correction: Literal["tddr"] | None


class SplitSettings(StrictModel):
    """How subjects are divided. ``label_tolerance`` bounds the label shares' difference."""

    method: Literal["subject"]
    train: Positive
    val: Positive
    test: Positive
    seed: int
    label_tolerance: Annotated[float, Field(gt=0, le=1)]

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        if abs(self.train + self.val + self.test - 1) > 1e-9:
            raise ValueError("train, val and test must add up to 1")
        return self


class OutputSettings(StrictModel):
    dir: str
    format: Literal["npz"]


class ConditionConfig(StrictModel):
    """One condition: one task family, in one population, recorded with one modality."""

    name: str
    description: str
    dataset_id: Annotated[str, Field(pattern=r"^ds\d{6}$")]
    dataset_version: str
    licence: Literal["CC0", "CC-BY", "CC-BY-4.0"]
    population: str
    subjects: Annotated[tuple[str, ...], Field(min_length=3)]
    sessions: tuple[str, ...] | None  # null: all of them
    include_tasks: Annotated[tuple[str, ...], Field(min_length=1)]
    runs: dict[str, tuple[str, ...]] | None  # by task; null, or a task left out: all of them
    modality: Modality
    sampling_rate: Positive
    window_len_sec: Positive
    stride_sec: Positive
    windows: Annotated[tuple[WindowRule, ...], Field(min_length=1)]
    preprocessing: EegPreprocessing | MegPreprocessing | IeegPreprocessing | FnirsPreprocessing
    split: SplitSettings
    output: OutputSettings

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        expected = {
            "eeg": EegPreprocessing,
            "meg": MegPreprocessing,
            "ieeg": IeegPreprocessing,
            "fnirs": FnirsPreprocessing,
        }[self.modality]
        if not isinstance(self.preprocessing, expected):
            raise ValueError(f"preprocessing does not have the settings of {self.modality}")
        if len(set(self.subjects)) != len(self.subjects):
            raise ValueError("a subject is listed twice")
        if unused := {rule.task for rule in self.windows} ^ set(self.include_tasks):
            raise ValueError(f"tasks without both a window rule and a download: {sorted(unused)}")
        if unknown := set(self.runs or ()) - set(self.include_tasks):
            raise ValueError(f"runs of tasks that are not included: {sorted(unknown)}")
        low, high = self.preprocessing.bandpass
        if not low < high < self.sampling_rate / 2:
            raise ValueError("bandpass must be increasing and end below half the sampling rate")
        if self.window_samples != self.window_len_sec * self.sampling_rate:
            raise ValueError("window_len_sec must be a whole number of samples")
        if Path(self.output.dir) != Path("data/processed", self.name):
            raise ValueError(f"output.dir must be data/processed/{self.name}")
        return self

    @property
    def window_samples(self) -> int:
        return round(self.window_len_sec * self.sampling_rate)

    @property
    def raw_dir(self) -> Path:
        return Path("data/raw", self.name)

    @property
    def interim_dir(self) -> Path:
        return Path("data/interim", self.name)

    @property
    def processed_dir(self) -> Path:
        return Path(self.output.dir)

    @property
    def splits_file(self) -> Path:
        return Path("data/splits", f"{self.name}.json")

    def file_name(self, split: str) -> str:
        """The name of one split's tensor file in ``processed_dir``."""
        return f"{self.modality}_{self.dataset_id}_{split}.npz"


def load_condition(path: str | Path) -> ConditionConfig:
    """Read and check one condition's file, whose name must be the condition's name."""
    path = Path(path)
    config = ConditionConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if config.name != path.stem:
        raise ValueError(f"{path} describes a condition named {config.name!r}")
    return config


def condition_from_args(description: str, argv: Sequence[str] | None = None) -> ConditionConfig:
    """The condition named by a stage's ``--config`` option."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True, help="configs/data/<name>.yaml")
    return load_condition(parser.parse_args(argv).config)
