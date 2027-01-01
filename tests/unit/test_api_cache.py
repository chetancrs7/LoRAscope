"""What the caches load, keep and forget. Nothing here loads an encoder."""

import threading
import time

import pytest

from lorascope.api.cache import WEIGHTS_FILE, AdapterCache, EncoderCache, LRUCache, TTLCache
from lorascope.api.errors import NotReadyError

pytestmark = pytest.mark.unit


class Calls(list):
    """Loads strings, and notes each time."""

    def __call__(self, *arguments):
        self.append(arguments)
        return "/".join(map(str, arguments[-2:]))


@pytest.fixture
def weights(tmp_path):
    file = tmp_path / WEIGHTS_FILE
    file.parent.mkdir()
    file.touch()
    return tmp_path


@pytest.fixture
def encoders(weights):
    loads = Calls()
    cache = EncoderCache(weights, 4, lambda path, modality: loads(modality))
    cache.loads = loads
    return cache


@pytest.fixture
def adapters(encoders):
    loads = Calls()
    cache = AdapterCache(encoders, 2, loads, lambda base, adapter: f"{base}+{adapter}")
    cache.loads = loads
    return cache


def test_an_encoder_is_loaded_once_per_modality(encoders):
    assert [encoders.get(m) for m in ("eeg", "meg", "eeg", "eeg")] == ["eeg", "meg", "eeg", "eeg"]
    assert encoders.loads == [("eeg",), ("meg",)]
    encoders.clear()
    encoders.get("eeg")
    assert len(encoders.loads) == 3


def test_the_encoder_used_longest_ago_is_dropped(weights):
    loads = Calls()
    cache = EncoderCache(weights, 2, lambda path, modality: loads(modality))
    for modality in ("eeg", "meg", "eeg", "ieeg", "eeg", "meg"):
        cache.get(modality)
    assert loads == [("eeg",), ("meg",), ("ieeg",), ("meg",)]


def test_missing_weights(tmp_path):
    cache = EncoderCache(tmp_path, 4)
    with pytest.raises(NotReadyError):
        cache.get("eeg")
    assert cache.modalities() == []


def test_simultaneous_requests_load_once(weights):
    loads = Calls()

    def slow(path, modality):
        time.sleep(0.05)
        return loads(modality)

    cache = EncoderCache(weights, 4, slow)
    threads = [threading.Thread(target=cache.get, args=("eeg",)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert loads == [("eeg",)]


def test_an_adapter_is_kept_by_version(adapters, encoders):
    assert adapters.get("eeg", "a", "1") == "eeg+a/1"
    assert adapters.get("eeg", "a", "2") == "eeg+a/2"
    assert adapters.get("eeg", "a", "1") == "eeg+a/1"
    assert adapters.loads == [("a", "1"), ("a", "2")]
    assert adapters.entries() == [("eeg", "a", "2"), ("eeg", "a", "1")]
    assert encoders.loads == [("eeg",)]


def test_the_adapter_used_longest_ago_is_dropped(adapters):
    for name in ("a", "b", "a", "c", "a", "b"):
        adapters.get("eeg", name, "1")
    assert [name for name, _ in adapters.loads] == ["a", "b", "c", "b"]


@pytest.mark.parametrize(
    ("arguments", "left"),
    [
        ({"name": "a", "version": "1"}, ["a@2", "b@1"]),
        ({"name": "a"}, ["b@1"]),
        ({"version": "1"}, ["a@2"]),
        ({}, []),
        ({"name": "zzz"}, ["a@1", "a@2", "b@1"]),
    ],
)
def test_invalidate(encoders, arguments, left):
    cache = AdapterCache(encoders, 8, Calls(), lambda base, adapter: adapter)
    for name, version in (("a", "1"), ("a", "2"), ("b", "1")):
        cache.get("eeg", name, version)
    cache.invalidate(**arguments)
    assert [f"{name}@{version}" for _, name, version in cache.entries()] == left


def test_the_shared_encoder_must_not_be_changed(encoders):
    cache = AdapterCache(encoders, 8, Calls(), lambda base, adapter: base)
    with pytest.raises(RuntimeError, match="shared encoder"):
        cache.get("eeg", "a", "1")
    assert cache.entries() == []


def test_a_failed_load_is_tried_again():
    cache: LRUCache[str, int] = LRUCache(2)
    with pytest.raises(ZeroDivisionError):
        cache.get("a", lambda: 1 // 0)
    assert cache.get("a", lambda: 1) == 1


def test_evicted_values_are_reported():
    gone = []
    cache: LRUCache[str, int] = LRUCache(1, lambda key, value: gone.append((key, value)))
    cache.get("a", lambda: 1)
    cache.get("b", lambda: 2)
    cache.clear()
    assert gone == [("a", 1), ("b", 2)]


def test_metadata_gets_outdated():
    now, values = [0.0], iter(range(9))
    cache: TTLCache[str, int] = TTLCache(60, lambda: now[0])
    seen = []
    for now[0] in (0, 59, 60, 61, 119.9, 120):
        seen.append(cache.get("a", lambda: next(values)))
    assert seen == [0, 0, 1, 1, 1, 2]
    cache.clear()
    assert cache.get("a", lambda: next(values)) == 3
