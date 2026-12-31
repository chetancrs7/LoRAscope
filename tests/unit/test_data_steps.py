"""The steps of the data pipeline on small made-up inputs. No dataset is needed."""

import json

import mne
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from lorascope import data
from lorascope.data.config import ConditionConfig, load_condition
from lorascope.data.loader import download_patterns, list_bids_files
from lorascope.data.preprocess import STEPS, bipolar_pairs, find_windows, robust_scale
from lorascope.data.tensorize import tensorize_condition
from lorascope.encoder.input_layers import INVALID
from tests import data_tools

pytestmark = pytest.mark.unit

RATE = 200


def make_config(name="eeg_oddball", **changes) -> ConditionConfig:
    """A real condition's settings with some of them replaced."""
    settings = yaml.safe_load(data_tools.CONFIGS[name].read_text())
    for key, value in changes.items():
        old = settings.get(key)
        settings[key] = {**old, **value} if isinstance(old, dict) else value
    return ConditionConfig.model_validate(settings)


def seconds(windows):
    return [(start / RATE, label) for start, label in windows]


def test_every_public_name_can_be_imported():
    assert sorted(name for names in data._MODULES.values() for name in names) == data.__all__
    assert all(getattr(data, name).__name__ == name for name in data.__all__)


# --- windows


def test_windows_cover_a_whole_recording():
    rules = [{"task": "rest", "label": "rest", "offset_sec": 1}]
    config = make_config(windows=rules, include_tasks=["rest"], window_len_sec=2, stride_sec=2)
    # 1-3, 3-5 and 5-7 s; 7-9 s does not fit into 8.9 s.
    assert seconds(find_windows(config, int(8.9 * RATE), "rest")) == [
        (1, "rest"),
        (3, "rest"),
        (5, "rest"),
    ]


def test_windows_start_at_listed_events():
    config = make_config()
    events = [
        {"onset": "0.5", "value": "standard"},
        {"onset": "2.25", "value": "oddball_with_reponse"},
        {"onset": "3", "value": "response"},  # not listed in the configuration
        {"onset": "9.5", "value": "noise"},  # its window would pass the end
        {"onset": "-0.1", "value": "noise"},  # began before the recording
    ]
    assert seconds(find_windows(config, 10 * RATE, "P300", events=events)) == [
        (0.5, "standard"),
        (2.25, "oddball"),
    ]


def test_windows_stay_inside_their_block():
    rule = {
        "task": "retest",
        "event_column": "event_type",
        "event_labels": {"StartPractice": "typing"},
        "block_sec": 10,
        "stride_sec": 2,
    }
    config = make_config(windows=[rule], include_tasks=["retest"], window_len_sec=8, stride_sec=8)
    events = [{"onset": "5", "event_type": "StartPractice"}]
    assert seconds(find_windows(config, 60 * RATE, "retest", events=events)) == [
        (5, "typing"),
        (7, "typing"),
    ]


def test_rules_can_depend_on_the_session():
    config = load_condition(data_tools.CONFIGS["eeg_rest_pd"])
    for session, label in (("on", "on_medication"), ("off", "off_medication")):
        assert {name for _, name in find_windows(config, 60 * RATE, "rest", session)} == {label}
    assert find_windows(config, 60 * RATE, "rest", "other") == []


# --- signals


def test_robust_scale():
    signal = np.random.default_rng(0).normal(5, 3e-13, (3, 10_001))  # as small as MEG
    signal[0] = 5
    signal[1, 0] = 1
    scaled = robust_scale(signal, clip=20)
    assert scaled.dtype == np.float32
    assert not scaled[0].any()
    assert scaled[1, 0] == -20
    assert np.median(scaled[2]) == pytest.approx(0, abs=1e-6)
    assert np.subtract(*np.percentile(scaled[2], [75, 25])) == pytest.approx(1)


def make_raw(names, kind, rate, seconds, positions=None):
    """Noise with a short pulse, 5 s after the start, that alternates in sign by channel."""
    times = np.arange(int(rate * seconds)) / rate
    pulse = np.exp(-(((times - 5) / 0.02) ** 2))
    signs = np.resize([1.0, -1.0], len(names))[:, None]
    noise = np.random.default_rng(1).normal(0, 1e-7, (len(names), len(times)))
    raw = mne.io.RawArray(noise + 1e-4 * signs * pulse, mne.create_info(names, rate, kind))
    if positions is not None:
        for channel, xyz in zip(raw.info["chs"], positions, strict=True):
            channel["loc"][:3] = xyz
    return raw


@pytest.mark.parametrize("original_rate", [200, 256, 1000])
def test_eeg_keeps_the_time_of_events_and_places_electrodes(original_rate):
    raw = make_raw(["Cz", "T7", "T8", "Oz"], "eeg", original_rate, 60)
    raw, positions = STEPS["eeg"](raw, make_config())
    assert raw.info["sfreq"] == RATE
    assert (np.abs(raw.get_data()).argmax(axis=1) == 5 * RATE).all()
    np.testing.assert_allclose(raw.get_data().mean(axis=0), 0, atol=1e-12)  # average reference
    # MNI305 in metres: x to the right, y to the front, z up.
    cz, left, right, back = positions
    assert positions.shape == (4, 3)
    assert cz[2] == positions[:, 2].max() and 0.08 < cz[2] < 0.12
    assert left[0] < -0.07 and right[0] > 0.07 and back[1] < -0.09


def test_eeg_with_an_unknown_electrode_is_an_error():
    with pytest.raises(ValueError, match="Nowhere"):
        STEPS["eeg"](make_raw(["Cz", "Nowhere"], "eeg", 200, 60), make_config())


def test_recording_shorter_than_the_filter_is_an_error():
    with pytest.raises(ValueError, match="filter spans"):
        STEPS["eeg"](make_raw(["Cz", "Oz"], "eeg", 200, 10), make_config())


@pytest.mark.parametrize("reference", ["average", "bipolar", None])
def test_ieeg_references_types_and_units(reference):
    names, xyz = ["A1", "A2", "A3", "B1"], np.array([[1, 2, 3], [3, 2, 3], [5, 2, 3], [9, 9, 9]])
    raw = make_raw(names, "ecog", 1000, 60, xyz / 100)
    raw.info["bads"] = ["B1"]
    config = make_config("ieeg_visual", preprocessing={"reference": reference})
    raw, positions = STEPS["ieeg"](raw, config)
    assert raw.info["sfreq"] == 500
    assert (np.abs(raw.get_data()).argmax(axis=1) == 5 * 500).all()
    expected = xyz[:3]
    if reference == "bipolar":
        assert raw.ch_names == ["A1-A2", "A2-A3"]
        expected = (xyz[:2] + xyz[1:3]) / 2
    else:
        assert raw.ch_names == ["A1", "A2", "A3"]
    np.testing.assert_allclose(positions[:, :3], expected / 100 * 4.348, rtol=1e-6)
    assert (positions[:, 3:5] == np.float32(INVALID)).all()
    assert (positions[:, 5] == 1).all()


def make_optical_raw(landmark_unit, shift):
    """Two source-detector pairs, 30 mm and 10 mm long, in a frame moved by ``shift``."""
    names = [f"S{i}_D{i} {wave}" for wave in (760, 850) for i in (1, 2)]
    info = mne.create_info(names, 10, "fnirs_cw_amplitude")
    raw = mne.io.RawArray(1 + make_raw(names, "misc", 10, 500).get_data() * 100, info)
    for channel, wave, length in zip(
        raw.info["chs"], (760, 760, 850, 850), (30, 10) * 2, strict=True
    ):
        middle = np.array([0, 0.09, 0.05]) + shift
        half = np.array([length / 2000, 0, 0])
        channel["loc"][:10] = [*middle, *(middle - half), *(middle + half), wave]
    points = {"nasion": [0, 0.1, 0], "lpa": [-0.08, 0, 0], "rpa": [0.08, 0, 0]}
    moved = {name: (np.array(xyz) + shift) * landmark_unit for name, xyz in points.items()}
    with raw.info._unlock():
        raw.info["dig"] = mne.channels.make_dig_montage(**moved, coord_frame="head").dig
    return raw


def test_fnirs_pairs_and_landmarks():
    config = make_config("fnirs_walking")
    raw, expected = STEPS["fnirs"](make_optical_raw(1, np.zeros(3)), config)
    assert raw.ch_names == ["S1_D1 hbo", "S1_D1 hbr"]  # the short pair is dropped
    assert raw.info["sfreq"] == 5
    np.testing.assert_array_equal(expected[0], expected[1])
    # The same head, described in another frame and with landmarks in a wrong unit.
    _, positions = STEPS["fnirs"](make_optical_raw(1e6, np.array([0.01, -0.01, -0.04])), config)
    np.testing.assert_allclose(positions, expected, atol=1e-6)


def test_bipolar_pairs_join_neighbours_only():
    assert bipolar_pairs(["A10", "A9", "A2", "A1", "B2", "REF"]) == [("A1", "A2"), ("A9", "A10")]


# --- files


def test_tensorize_pads_and_labels(tmp_path):
    """Two recordings with 3 and 2 channels, whose samples hold their own number."""
    config = make_config(subjects=["1", "2", "3"], window_len_sec=0.05, stride_sec=0.05)
    index = []
    for subject, channels in (("1", 3), ("2", 2), ("3", 2)):
        signal = np.arange(30, dtype=np.float32) + 100 * np.arange(channels)[:, None] + 1
        name = f"sub-{subject}_task-P300"
        np.savez(
            tmp_path / f"{name}.npz",
            signal=np.float32(signal),
            channel_positions=np.full((channels, 3), int(subject), np.float32),
            channel_names=np.array(["x"] * channels),
            window_starts=np.array([0, 7]),
            window_labels=np.array(["standard", "oddball"]),
        )
        index.append({"recording": name, "subject": subject, "channels": channels, "windows": 2})
    (tmp_path / "index.json").write_text(json.dumps({"recordings": index}))

    splits = {"train": {"subjects": ["1", "3"]}, "test": {"subjects": ["2"]}}
    train, test = tensorize_condition(config, splits, tmp_path, tmp_path / "out")
    with np.load(train) as file:
        assert file["inputs"].shape == (4, 3, 10)
        np.testing.assert_array_equal(file["inputs"][1, 2], 200 + 7 + np.arange(10) + 1)
        assert not file["inputs"][2:, 2].any()
        assert (file["channel_positions"][2:, 2] == np.float32(INVALID)).all()
        assert (file["channel_positions"][2:, :2] == 3).all()
        assert file["subject_ids"].tolist() == ["1", "1", "3", "3"]
        assert file["window_ids"].tolist() == [0, 1, 4, 5]
        labels = file["label_names"][file["labels"]].tolist()
        assert labels == ["standard", "oddball"] * 2
        np.testing.assert_allclose(file["start_seconds"], [0, 7 / RATE] * 2)
    with np.load(test) as file:
        assert file["inputs"].shape == (2, 3, 10)
        assert file["window_ids"].tolist() == [2, 3]


def test_list_bids_files(tmp_path):
    for name in (
        "sub-2/eeg/sub-2_task-a_eeg.bdf",
        "sub-1/ses-1/eeg/sub-1_ses-1_task-a_eeg.set",
        "sub-1/ses-1/eeg/sub-1_ses-1_task-a_eeg.json",
        "sub-1/meg/sub-1_task-a_meg.ds/sub-1_task-a_meg.res4",
        "sub-1/nirs/sub-1_task-a_nirs.snirf",
        "derivatives/sub-1/eeg/sub-1_task-a_eeg.set",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    found = {
        kind: [path.name for path in paths] for kind, paths in list_bids_files(tmp_path).items()
    }
    assert found == {
        "eeg": ["sub-1_ses-1_task-a_eeg.set", "sub-2_task-a_eeg.bdf"],
        "meg": ["sub-1_task-a_meg.ds"],
        "fnirs": ["sub-1_task-a_nirs.snirf"],
    }


def test_download_patterns_name_only_what_was_asked_for():
    patterns = download_patterns(["1", "2"], ["rest", "go"], ["a"], {"rest": ["1"]}, ["x.tsv"])
    assert patterns == [
        "/*.json",
        "/sub-1/ses-a/**/*_task-rest_*run-1_*",
        "/sub-1/ses-a/**/*_task-go_*",
        "/sub-1/ses-a/**/*_x.tsv",
        "/sub-2/ses-a/**/*_task-rest_*run-1_*",
        "/sub-2/ses-a/**/*_task-go_*",
        "/sub-2/ses-a/**/*_x.tsv",
    ]


# --- settings


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"window_length": 1}, "Extra inputs"),
        ({"licence": "CC-BY-SA"}, "licence"),
        ({"subjects": ["1", "2"]}, "at least 3"),
        ({"subjects": ["1", "2", "2"]}, "twice"),
        ({"include_tasks": ["P300", "rest"]}, "window rule"),
        ({"window_len_sec": 0.333}, "whole number of samples"),
        ({"preprocessing": {"bandpass": [0.1, 100]}}, "half the sampling rate"),
        ({"modality": "meg"}, "settings of meg"),
        ({"split": {"train": 0.8}}, "add up to 1"),
        ({"runs": {"rest": ["1"]}}, "not included"),
        ({"output": {"dir": "data/elsewhere"}}, "output.dir"),
        ({"windows": [{"task": "P300"}]}, "either label"),
    ],
)
def test_faulty_settings_are_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        make_config(**changes)


def test_file_name_must_be_the_condition_name(tmp_path):
    copy = tmp_path / "other.yaml"
    copy.write_text(data_tools.CONFIGS["eeg_oddball"].read_text())
    with pytest.raises(ValueError, match="eeg_oddball"):
        load_condition(copy)
