"""Downloads parts of OpenNeuro datasets, and lists the recordings in a BIDS folder."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import openneuro

from lorascope.data.config import condition_from_args

#: BIDS file name suffix of each modality.
SUFFIXES = {"eeg": "eeg", "meg": "meg", "ieeg": "ieeg", "nirs": "fnirs"}
#: What a recording's file (for CTF systems, its folder) can end in.
EXTENSIONS = {".bdf", ".ds", ".edf", ".fif", ".set", ".snirf", ".vhdr"}
#: Files that describe the sensors of a whole session, and so name no task. MEG and fNIRS
#: recordings hold their sensor positions themselves, and EEG uses a template.
SENSOR_FILES = {"ieeg": ("electrodes.tsv", "coordsystem.json")}


def download_patterns(
    subjects: Sequence[str],
    include_tasks: Sequence[str] | None = None,
    sessions: Sequence[str] | None = None,
    runs: Mapping[str, Sequence[str]] | None = None,
    sensor_files: Sequence[str] = (),
) -> list[str]:
    """The files to fetch, as openneuro-py patterns: only what was asked for.

    openneuro-py fails if one of them matches nothing, so a misspelt subject, session, task
    or run is an error, and not just a smaller dataset.
    """
    names = []
    for task in include_tasks or ["*"]:
        chosen = (runs or {}).get(task)
        names += [f"*_task-{task}_*run-{run}_*" for run in chosen or ()] or [f"*_task-{task}_*"]
    names += [f"*_{file}" for file in sensor_files]

    folders = [f"/sub-{subject}" for subject in subjects]
    if sessions is not None:
        folders = [f"{folder}/ses-{session}" for folder in folders for session in sessions]
    # The first pattern stands for the settings that all subjects share.
    return ["/*.json", *(f"{folder}/**/{name}" for folder in folders for name in names)]


def openneuro_download(
    dataset_id: str,
    version: str,
    subjects: Sequence[str],
    include_tasks: Sequence[str] | None = None,
    *,
    target_dir: str | Path,
    sessions: Sequence[str] | None = None,
    runs: Mapping[str, Sequence[str]] | None = None,
    sensor_files: Sequence[str] = (),
) -> None:
    """Download one version of a dataset, limited to the given subjects and tasks.

    openneuro-py verifies the size and the checksum of every file.
    """
    openneuro.download(
        dataset=dataset_id,
        tag=version,
        target_dir=target_dir,
        include=download_patterns(subjects, include_tasks, sessions, runs, sensor_files),
        max_concurrent_downloads=8,
    )


def list_bids_files(bids_root: str | Path) -> dict[str, list[Path]]:
    """The recordings below ``bids_root``, sorted by path and grouped by modality."""
    groups: dict[str, list[Path]] = {}
    for path in sorted(Path(bids_root).glob("sub-*/**/sub-*")):
        suffix = path.stem.rsplit("_", 1)[-1]
        if path.suffix in EXTENSIONS and suffix in SUFFIXES and path.parent.suffix != ".ds":
            groups.setdefault(SUFFIXES[suffix], []).append(path)
    return groups


def main() -> None:
    config = condition_from_args("Download the raw data of one condition.")
    openneuro_download(
        config.dataset_id,
        config.dataset_version,
        config.subjects,
        config.include_tasks,
        target_dir=config.raw_dir,
        sessions=config.sessions,
        runs=config.runs,
        sensor_files=SENSOR_FILES.get(config.modality, ()),
    )


if __name__ == "__main__":
    main()
