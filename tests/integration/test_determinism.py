"""The same configuration and dataset version give the same bytes."""

import json

import pytest

from lorascope.data import preprocess_condition, tensorize_condition
from lorascope.data.manifest import file_sha256
from tests import data_tools

pytestmark = pytest.mark.integration


def hashes(folder):
    return {path.name: file_sha256(path) for path in sorted(folder.iterdir())}


def test_pipeline_gives_identical_bytes(tmp_path):
    folders = [data_tools.ROOT / data_tools.config_of(name).raw_dir for name in data_tools.CONFIGS]
    sizes = {
        folder.name: sum(file.stat().st_size for file in data_tools.require(folder).rglob("*"))
        for folder in folders
    }
    config = data_tools.config_of(min(sizes, key=sizes.__getitem__))
    split_file = data_tools.require(data_tools.ROOT / config.splits_file)
    splits = json.loads(split_file.read_text())["splits"]

    results = []
    for run in ("first", "second"):
        interim, processed = tmp_path / run / "interim", tmp_path / run / "processed"
        preprocess_condition(config, data_tools.ROOT / config.raw_dir, interim)
        tensorize_condition(config, splits, interim, processed)
        results.append((hashes(interim), hashes(processed)))
    assert results[0] == results[1]

    # DVC ran the stages in other processes, where for example sets have another order.
    interim, processed = results[0]
    assert interim == hashes(data_tools.require(data_tools.ROOT / config.interim_dir))
    assert processed == hashes(data_tools.require(data_tools.ROOT / config.processed_dir))
