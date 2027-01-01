"""Which windows the API reads for a request."""

import json

import numpy as np
import pytest

from lorascope.api.corpus import Corpus
from lorascope.api.errors import InvalidRequestError, NotFoundError, NotReadyError
from lorascope.api.schemas import ConditionRef
from lorascope.data.manifest import read_rows
from tests.api_tools import COUNTS, write_corpus

pytestmark = pytest.mark.unit


@pytest.fixture
def corpus(tmp_path):
    write_corpus(tmp_path)
    return Corpus(tmp_path / "data/manifest.json", tmp_path / "data")


def rest(**values):
    return ConditionRef(name="rest", **values)


@pytest.mark.parametrize("rows", [[0], [5], [1, 2, 4], [0, 1, 2, 3, 4, 5], []])
def test_read_rows(tmp_path, rows):
    values = np.random.default_rng(0).normal(size=(6, 3, 50)).astype(np.float32)
    np.savez_compressed(tmp_path / "x.npz", other=np.zeros(9), values=values)
    np.testing.assert_array_equal(read_rows(tmp_path / "x.npz", "values", rows), values[rows])


@pytest.mark.parametrize("rows", [[6], [-1], [2, 1], [1, 1]])
def test_rows_that_cannot_be_read(tmp_path, rows):
    np.savez_compressed(tmp_path / "x.npz", values=np.zeros((6, 2)))
    with pytest.raises(ValueError, match="ascending"):
        read_rows(tmp_path / "x.npz", "values", rows)


def test_other_orders_and_types_are_refused(tmp_path):
    arrays = {"fortran": np.asfortranarray(np.zeros((3, 2))), "objects": np.array([{}, {}])}
    np.savez(tmp_path / "x.npz", **arrays)
    for name in arrays:
        with pytest.raises(ValueError, match="plain array"):
            read_rows(tmp_path / "x.npz", name, [0])


@pytest.mark.parametrize("split", COUNTS)
def test_windows_are_those_of_the_file(corpus, tmp_path, split):
    batch = corpus.load(rest(split=split, sample_indices=[3, 0]))
    assert (batch.indices, batch.split, batch.condition.name) == ((0, 3), split, "rest")
    with np.load(tmp_path / f"data/processed/rest/{split}.npz") as file:
        for key, name in (
            ("x", "inputs"),
            ("channel_positions", "channel_positions"),
            ("label", "labels"),
        ):
            np.testing.assert_array_equal(batch.windows[key], file[name][[0, 3]])


def test_random_windows_depend_on_the_seed(corpus):
    first, again, other = (corpus.choose(rest(seed=seed)) for seed in (1, 1, 2))
    assert first == again != other
    assert len(set(first)) == 8 and list(first) == sorted(first) and max(first) < COUNTS["val"]


def test_batch_size(corpus, tmp_path):
    assert len(corpus.choose(rest(batch_size=24))) == 24
    with pytest.raises(InvalidRequestError, match="24 windows"):
        corpus.choose(rest(batch_size=25))
    small = Corpus(corpus.manifest_path, corpus.data_root, default_size=3, max_size=4)
    assert len(small.choose(rest())) == 3
    assert len(small.choose(rest(batch_size=4))) == 4
    for values in ({"batch_size": 5}, {"sample_indices": [0, 1, 2, 3, 4]}):
        with pytest.raises(InvalidRequestError, match="at most 4"):
            small.choose(rest(**values))
    # The default does not fail for a small split. Only an explicit size does.
    assert len(corpus.choose(rest(split="test"))) == COUNTS["test"]


def test_what_does_not_exist(corpus, tmp_path):
    with pytest.raises(NotFoundError) as caught:
        corpus.load(ConditionRef(name="zzz"))
    assert caught.value.details == {"valid_conditions": ["rest"]}
    with pytest.raises(InvalidRequestError, match="no window 24"):
        corpus.choose(rest(sample_indices=[1, 24]))
    (tmp_path / "data/processed/rest/val.npz").unlink()
    with pytest.raises(NotReadyError, match="not on this server"):
        corpus.load(rest())


def test_files_that_do_not_fit_the_manifest(corpus, tmp_path):
    file = tmp_path / "data/processed/rest/val.npz"
    file.write_bytes((tmp_path / "data/processed/rest/train.npz").read_bytes())
    with pytest.raises(NotReadyError, match="do not fit"):
        corpus.load(rest())


def test_a_new_manifest_is_noticed(corpus):
    assert corpus.condition("rest") is corpus.condition("rest")
    manifest = json.loads(corpus.manifest_path.read_text())
    manifest["conditions"][0]["name"] = "another"
    corpus.manifest_path.write_text(json.dumps(manifest))
    assert [c.name for c in corpus.manifest().conditions] == ["another"]
