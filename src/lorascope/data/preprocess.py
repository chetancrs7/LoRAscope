"""Turns raw BIDS recordings into continuous signals in the form that the encoder reads.

Each recording becomes one ``.npz`` file in ``data/interim/<condition>`` with the filtered,
resampled and scaled signal, the sensor positions, and the start and label of each window.
``index.json`` lists the recordings in the order that all later stages keep.

The order of the steps and the coordinate frames follow the preprocessing that the encoder
was pretrained with; docs/data.md lists the differences. Nothing here draws random numbers.
"""

import csv
import dataclasses
import functools
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mne
import mne_bids
import numpy as np
import numpy.typing as npt

from lorascope.data.config import (
    ConditionConfig,
    EegPreprocessing,
    FnirsPreprocessing,
    IeegPreprocessing,
    MegPreprocessing,
    condition_from_args,
)
from lorascope.data.loader import list_bids_files
from lorascope.encoder.input_layers import INVALID, N_FEATURES

FloatArray = npt.NDArray[np.float32]

INDEX = "index.json"
#: The channel type codes of the pretrained model, for the types that MNE gives iEEG.
IEEG_TYPE_CODES = {"ecog": 1, "seeg": 2, "dbs": 3}
#: Only used to find by which power of ten landmarks were scaled.
TYPICAL_EAR_DISTANCE_M = 0.15


@dataclasses.dataclass(frozen=True)
class Recording:
    """One preprocessed recording and its windows."""

    signal: FloatArray  # (channels, samples)
    channel_positions: FloatArray  # (channels, columns that the encoder expects)
    channel_names: tuple[str, ...]
    window_starts: npt.NDArray[np.int64]  # in samples
    window_labels: tuple[str, ...]


# --- windows ---------------------------------------------------------------------------


def read_events(recording: Path) -> list[dict[str, str]]:
    """The rows of the recording's ``events.tsv``; none if it has no such file."""
    path = recording.with_name(recording.stem.rsplit("_", 1)[0] + "_events.tsv")
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:  # some start with a BOM
        return list(csv.DictReader(file, delimiter="\t"))


def find_windows(
    config: ConditionConfig,
    n_samples: int,
    task: str,
    session: str | None = None,
    events: Sequence[Mapping[str, str]] = (),
) -> list[tuple[int, str]]:
    """The start sample and label of each window that fits, in order of time."""
    rate, length = config.sampling_rate, config.window_len_sec
    windows: list[tuple[int, str]] = []
    for rule in config.windows:
        if rule.task != task or rule.session not in (None, session):
            continue
        stride = rule.stride_sec or config.stride_sec
        blocks: list[tuple[float, float, str]] = []  # start, duration, label
        if rule.label is not None:
            blocks.append((rule.offset_sec, n_samples / rate - rule.offset_sec, rule.label))
        else:
            assert rule.event_column is not None and rule.event_labels is not None
            for event in events:
                label = rule.event_labels.get(event[rule.event_column])
                if label is not None:
                    start = float(event["onset"]) + rule.offset_sec
                    blocks.append((start, rule.block_sec or length, label))
        for start, duration, label in blocks:
            count = int((duration - length) / stride + 1e-9) + 1 if duration >= length else 0
            samples = [round((start + i * stride) * rate) for i in range(count)]
            windows += [
                (s, label) for s in samples if s >= 0 and s + config.window_samples <= n_samples
            ]
    return sorted(windows, key=lambda window: window[0])


# --- steps that modalities share -------------------------------------------------------


def _drop_channels(raw: Any, settings: Any) -> None:
    unwanted = set(settings.drop_channels) & set(raw.ch_names)
    if settings.drop_bads:
        unwanted |= set(raw.info["bads"])
    raw.drop_channels(sorted(unwanted, key=raw.ch_names.index))
    # From here on the remaining channels are all used. MNE would leave "bad" ones out.
    raw.info["bads"] = []


def _notch(raw: Any, mains: Sequence[float]) -> None:
    nyquist = raw.info["sfreq"] / 2
    harmonics = {f * k for f in mains for k in range(1, int(nyquist / f) + 1)}
    # MNE's stop band reaches f / 400 + 0.5 Hz above the frequency, and must fit.
    fitting = sorted(f for f in harmonics if f + f / 400 + 0.5 < nyquist)
    if fitting:
        raw.notch_filter(fitting, picks="all", n_jobs=1)


def _bandpass(raw: Any, band: tuple[float, float]) -> None:
    low, high = band
    kernel = mne.filter.create_filter(None, raw.info["sfreq"], low, high)
    if len(kernel) > raw.n_times:
        raise ValueError(
            f"the {low}-{high} Hz filter spans {len(kernel) / raw.info['sfreq']:.0f} s, more than "
            f"the {raw.times[-1]:.0f} s recording"
        )
    raw.filter(low, high, picks="all", n_jobs=1)


def _resample(raw: Any, rate: float) -> None:
    if raw.info["sfreq"] != rate:
        raw.resample(rate, n_jobs=1)


def robust_scale(signal: npt.NDArray[np.float64], clip: float) -> FloatArray:
    """Each channel minus its median, over its interquartile range, limited to ±``clip``."""
    low, median, high = np.percentile(signal, [25, 50, 75], axis=1, keepdims=True)
    spread = high - low
    spread[spread == 0] = 1  # a constant channel becomes zeros
    scaled: FloatArray = np.clip((signal - median) / spread, -clip, clip).astype(np.float32)
    return scaled


@functools.cache
def _head_to_mni() -> npt.NDArray[np.float64]:
    """From MNE's head frame to MNI305, in metres, by the landmarks of the average brain."""
    path = Path(mne.__file__).parent / "data" / "fsaverage" / "fsaverage-trans.fif"
    trans = mne.read_trans(path)
    if trans["from"] != mne.io.constants.FIFF.FIFFV_COORD_HEAD:
        trans = mne.transforms.invert_transform(trans)
    return np.asarray(trans["trans"], dtype=np.float64)


def _file_to_head(raw: Any) -> npt.NDArray[np.float64]:
    """From the frame of the file's landmarks (nose and ears) to MNE's head frame, in metres.

    This is the identity for a file that uses the head frame. fNIRS files often do not, and
    MNE can read their landmarks, but not their sensors, in a wrong unit.
    """
    fiff = mne.io.constants.FIFF
    points = {
        int(point["ident"]): np.asarray(point["r"], dtype=np.float64)
        for point in raw.info["dig"] or ()
        if point["kind"] == fiff.FIFFV_POINT_CARDINAL
    }
    idents = (fiff.FIFFV_POINT_NASION, fiff.FIFFV_POINT_LPA, fiff.FIFFV_POINT_RPA)
    if not set(idents) <= points.keys():
        raise ValueError("the recording has no nasion and ear landmarks")
    nasion, left, right = (points[ident] for ident in idents)
    unit = 10.0 ** round(np.log10(TYPICAL_EAR_DISTANCE_M / np.linalg.norm(right - left)))
    return np.asarray(
        mne.transforms.get_ras_to_neuromag_trans(nasion * unit, left * unit, right * unit)
    )


def _locations(raw: Any) -> npt.NDArray[np.float64]:
    return np.array([channel["loc"] for channel in raw.info["chs"]], dtype=np.float64)


def _require_positions(xyz: npt.NDArray[np.float64], names: Sequence[str]) -> None:
    missing = ~np.isfinite(xyz).all(axis=1) | (xyz == 0).all(axis=1)
    if missing.any():
        lacking = [name for name, is_missing in zip(names, missing, strict=True) if is_missing]
        raise ValueError(f"channels without a position: {lacking}")


# --- one function per modality ---------------------------------------------------------


def _eeg(raw: Any, config: ConditionConfig) -> tuple[Any, FloatArray]:
    settings = config.preprocessing
    assert isinstance(settings, EegPreprocessing)
    _drop_channels(raw, settings)
    raw.pick("eeg")
    raw.set_montage(settings.montage, match_case=False)
    if settings.reference == "average":
        raw.set_eeg_reference("average", projection=False)
    _notch(raw, settings.notch_hz)
    _bandpass(raw, settings.bandpass)
    _resample(raw, config.sampling_rate)
    xyz = _locations(raw)[:, :3]
    _require_positions(xyz, raw.ch_names)
    return raw, mne.transforms.apply_trans(_head_to_mni(), xyz).astype(np.float32)


def _meg(raw: Any, config: ConditionConfig) -> tuple[Any, FloatArray]:
    settings = config.preprocessing
    assert isinstance(settings, MegPreprocessing)
    grade = settings.gradient_compensation
    # This needs the reference sensors, so it comes before they are dropped.
    if grade is not None and raw.compensation_grade != grade:
        raw.apply_gradient_compensation(grade)
    raw.pick(["mag", "grad"], exclude=())  # "meg" would keep the reference sensors
    _drop_channels(raw, settings)
    _notch(raw, settings.notch_hz)
    _bandpass(raw, settings.bandpass)
    _resample(raw, config.sampling_rate)

    kinds = raw.get_channel_types()
    locations = _locations(raw)
    # Gradient direction of planar gradiometers, and the normal of any other coil.
    direction = np.array(
        [
            loc[3:6] if kind == "grad" else loc[9:12]
            for loc, kind in zip(locations, kinds, strict=True)
        ]
    )
    to_mni = _head_to_mni() @ raw.info["dev_head_t"]["trans"]
    _require_positions(locations[:, :3], raw.ch_names)
    columns = [
        mne.transforms.apply_trans(to_mni, locations[:, :3]),
        mne.transforms.apply_trans(to_mni, direction, move=False),
        np.array([[kind == "mag", kind == "grad"] for kind in kinds]),
    ]
    return raw, np.concatenate(columns, axis=1).astype(np.float32)


def bipolar_pairs(names: Sequence[str]) -> list[tuple[str, str]]:
    """Neighbouring contacts, by name: ``A1`` and ``A2``, but not ``A2`` and ``B3``."""
    numbered = {}
    for name in names:
        if match := re.fullmatch(r"(.*?)(\d+)", name):
            numbered[match[1], int(match[2])] = name
    return [
        (name, numbered[lead, number + 1])
        for (lead, number), name in sorted(numbered.items())
        if (lead, number + 1) in numbered
    ]


def _ieeg(raw: Any, config: ConditionConfig) -> tuple[Any, FloatArray]:
    settings = config.preprocessing
    assert isinstance(settings, IeegPreprocessing)
    raw.pick([kind for kind in IEEG_TYPE_CODES if kind in raw], exclude=())
    _drop_channels(raw, settings)
    xyz = dict(zip(raw.ch_names, _locations(raw)[:, :3], strict=True))
    _require_positions(np.array(list(xyz.values())), raw.ch_names)
    kinds = dict(zip(raw.ch_names, raw.get_channel_types(), strict=True))
    if settings.reference == "average":
        raw.set_eeg_reference("average", projection=False, ch_type=sorted(set(kinds.values())))
    elif settings.reference == "bipolar":
        pairs = bipolar_pairs(raw.ch_names)
        first, second = ([pair[i] for pair in pairs] for i in (0, 1))
        joined = [f"{a}-{b}" for a, b in pairs]
        raw = mne.set_bipolar_reference(raw, first, second, joined, copy=False)
        raw.pick(joined)
        xyz = {name: (xyz[a] + xyz[b]) / 2 for name, (a, b) in zip(joined, pairs, strict=True)}
        kinds = {name: kinds[a] for name, (a, _) in zip(joined, pairs, strict=True)}
    _notch(raw, settings.notch_hz)
    _bandpass(raw, settings.bandpass)
    _resample(raw, config.sampling_rate)

    positions = np.full((len(raw.ch_names), N_FEATURES), INVALID, np.float32)
    positions[:, :3] = [xyz[name] * settings.position_scale for name in raw.ch_names]
    positions[:, -1] = [IEEG_TYPE_CODES[kinds[name]] for name in raw.ch_names]
    return raw, positions


def _fnirs(raw: Any, config: ConditionConfig) -> tuple[Any, FloatArray]:
    settings = config.preprocessing
    assert isinstance(settings, FnirsPreprocessing)
    nirs = mne.preprocessing.nirs
    raw.pick("fnirs", exclude=())
    _drop_channels(raw, settings)
    file_to_mni = _head_to_mni() @ _file_to_head(raw)
    # By name, the two wavelengths of a pair are neighbours, as the encoder needs them.
    raw.reorder_channels(sorted(raw.ch_names))
    distance = nirs.source_detector_distances(raw.info)
    keep = distance > settings.min_distance_m
    if settings.max_distance_m is not None:
        keep &= distance < settings.max_distance_m
    raw.pick([name for name, is_kept in zip(raw.ch_names, keep, strict=True) if is_kept])

    raw = nirs.optical_density(raw)
    if settings.motion_correction == "tddr":
        raw = nirs.temporal_derivative_distribution_repair(raw)
    raw = nirs.beer_lambert_law(raw, ppf=settings.partial_pathlength_factor)
    if raw.get_channel_types() != ["hbo", "hbr"] * (len(raw.ch_names) // 2):
        raise ValueError("the channels are not in (HbO, HbR) pairs")
    _notch(raw, settings.notch_hz)
    _bandpass(raw, settings.bandpass)
    _resample(raw, config.sampling_rate)

    xyz = _locations(raw)[:, :3]
    _require_positions(xyz, raw.ch_names)
    positions = np.full((len(raw.ch_names), N_FEATURES), INVALID, np.float32)
    positions[:, :3] = mne.transforms.apply_trans(file_to_mni, xyz)
    return raw, positions


STEPS = {"eeg": _eeg, "meg": _meg, "ieeg": _ieeg, "fnirs": _fnirs}


# --- the stage -------------------------------------------------------------------------


def preprocess_recording(path: Path, config: ConditionConfig) -> Recording:
    """Read and preprocess one recording, and find its windows."""
    bids_path = mne_bids.get_bids_path_from_fname(path)
    with mne.utils.use_log_level("ERROR"):
        rename = config.preprocessing.rename_channels
        raw = mne_bids.read_raw_bids(bids_path, on_ch_mismatch="rename" if rename else "raise")
        # Eye-tracker channels are never used, and MNE cannot tell the type of any channel
        # while there is one that mne-bids has marked as such.
        eyes = mne.io.constants.FIFF.FIFFV_EYETRACK_CH
        raw.drop_channels([ch["ch_name"] for ch in raw.info["chs"] if ch["kind"] == eyes])
        raw.load_data()
        raw, positions = STEPS[config.modality](raw, config)
    signal = raw.get_data()
    if not np.isfinite(signal).all():
        raise ValueError(f"{path.name} has values that are not finite")
    windows = find_windows(
        config, signal.shape[1], bids_path.task, bids_path.session, read_events(path)
    )
    if not windows:
        raise ValueError(f"{path.name} has no windows: check the rules in the configuration")
    starts, labels = zip(*windows, strict=True)
    return Recording(
        signal=robust_scale(signal, config.preprocessing.clip),
        channel_positions=positions,
        channel_names=tuple(raw.ch_names),
        window_starts=np.array(starts, dtype=np.int64),
        window_labels=labels,
    )


def preprocess_condition(
    config: ConditionConfig, raw_dir: str | Path, output_dir: str | Path
) -> list[dict[str, Any]]:
    """Preprocess every recording in ``raw_dir``, and return the index that is written."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for path in list_bids_files(raw_dir)[config.modality]:
        recording = preprocess_recording(path, config)
        bids_path = mne_bids.get_bids_path_from_fname(path)
        name = path.stem.rsplit("_", 1)[0]
        np.savez(
            output_dir / f"{name}.npz",
            signal=recording.signal,
            channel_positions=recording.channel_positions,
            channel_names=np.array(recording.channel_names),
            window_starts=recording.window_starts,
            window_labels=np.array(recording.window_labels),
        )
        index.append(
            {
                "recording": name,
                "subject": bids_path.subject,
                "session": bids_path.session,
                "task": bids_path.task,
                "run": bids_path.run,
                "channels": recording.signal.shape[0],
                "samples": recording.signal.shape[1],
                "windows": len(recording.window_starts),
                "labels": dict(sorted(Counter(recording.window_labels).items())),
            }
        )
        print(json.dumps(index[-1]), flush=True)
    text = json.dumps({"condition": config.name, "recordings": index}, indent=2)
    (output_dir / INDEX).write_text(text + "\n", encoding="utf-8")
    return index


def main() -> None:
    config = condition_from_args("Preprocess the recordings of one condition.")
    preprocess_condition(config, config.raw_dir, config.interim_dir)


if __name__ == "__main__":
    main()
