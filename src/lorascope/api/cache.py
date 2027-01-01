"""Keeps encoders, adapted encoders and metadata in memory."""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from pathlib import Path

from lorascope.api.errors import NotReadyError
from lorascope.encoder import Encoder
from lorascope.encoder.weights import list_modalities
from lorascope.lora import LoRAAdapter, apply_adapter, share_frozen_weights

logger = logging.getLogger(__name__)

#: Where the weights are, below the folder for weights.
WEIGHTS_FILE = Path("universal-brain-xtiny-npz/encoder.npz")


class LRUCache[K: Hashable, V]:
    """Keeps the ``max_size`` values that were used last. Safe to use from several threads.

    A lock is held while a value is loaded. A second request for it therefore waits for the
    first one and does not load it again.
    """

    def __init__(self, max_size: int, on_evict: Callable[[K, V], None] | None = None) -> None:
        self.max_size = max_size
        self._on_evict = on_evict
        self._values: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: K, load: Callable[[], V]) -> V:
        with self._lock:
            if key in self._values:
                self._values.move_to_end(key)
                return self._values[key]
            value = self._values[key] = load()
            if len(self._values) > self.max_size:
                self._drop(next(iter(self._values)))
            return value

    def keys(self) -> list[K]:
        """From the one that was used longest ago to the one that was used last."""
        with self._lock:
            return list(self._values)

    def remove(self, matches: Callable[[K], bool]) -> None:
        with self._lock:
            for key in [key for key in self._values if matches(key)]:
                self._drop(key)

    def clear(self) -> None:
        self.remove(lambda key: True)

    def _drop(self, key: K) -> None:
        value = self._values.pop(key)
        if self._on_evict is not None:
            self._on_evict(key, value)


class TTLCache[K: Hashable, V]:
    """Keeps values for ``ttl`` seconds. Errors are not kept."""

    def __init__(self, ttl: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl = ttl
        self._clock = clock
        self._values: dict[K, tuple[float, V]] = {}
        self._lock = threading.Lock()

    def get(self, key: K, load: Callable[[], V]) -> V:
        now = self._clock()
        with self._lock:
            if key in self._values and now < self._values[key][0]:
                return self._values[key][1]
        value = load()
        with self._lock:
            self._values = {k: entry for k, entry in self._values.items() if now < entry[0]}
            self._values[key] = now + self.ttl, value
        return value

    def clear(self) -> None:
        with self._lock:
            self._values = {}


class EncoderCache:
    """The frozen encoders, one per modality, loaded when they are first needed.

    Loading one is the slowest step of a first request: about a second for the XTiny model,
    and more for a larger one. If there are more modalities than ``max_size``, the one that
    was used longest ago is dropped and has to be loaded again.

    An encoder from here is shared by all requests and must never be modified.
    """

    def __init__(
        self,
        weights_dir: Path,
        max_size: int,
        load: Callable[[Path, str], Encoder] = Encoder,
    ) -> None:
        self.weights_file = Path(weights_dir) / WEIGHTS_FILE
        self._load = load
        self._encoders: LRUCache[str, Encoder] = LRUCache(max_size)

    def get(self, modality: str) -> Encoder:
        def load() -> Encoder:
            if not self.weights_file.is_file():
                raise NotReadyError("the encoder weights are not on this server")
            logger.info("loading the %s encoder", modality)
            return self._load(self.weights_file, modality)

        return self._encoders.get(modality, load)

    def modalities(self) -> list[str]:
        """The modalities that weights are present for. Loads none of them."""
        return list_modalities(self.weights_file) if self.weights_file.is_file() else []

    def clear(self) -> None:
        self._encoders.clear()


def adapt(base: Encoder, adapter: LoRAAdapter) -> Encoder:
    """A new encoder with the adapter. It uses the frozen weights of ``base``, which stays as it
    is, so these are in memory only once."""
    adapted = apply_adapter(base, adapter)
    share_frozen_weights(adapted, base)
    return adapted


class AdapterCache:
    """Encoders with an adapter, by modality, adapter name and version.

    A version never changes, so an entry never gets outdated: moving an alias to another
    version leads to another key. Beyond ``max_size`` entries, the one that was used longest
    ago is dropped.

    Each entry is an encoder of its own with its own LoRA layers, but all of them use the frozen
    weights of the encoder in ``encoder_cache``.
    """

    def __init__(
        self,
        encoder_cache: EncoderCache,
        max_size: int,
        load_adapter: Callable[[str, str], LoRAAdapter],
        apply: Callable[[Encoder, LoRAAdapter], Encoder] = adapt,
    ) -> None:
        self._encoder_cache = encoder_cache
        self._load_adapter = load_adapter
        self._apply = apply
        self._encoders: LRUCache[tuple[str, str, str], Encoder] = LRUCache(max_size)

    def get(self, modality: str, name: str, version: str) -> Encoder:
        def load() -> Encoder:
            adapter = self._load_adapter(name, version)
            base = self._encoder_cache.get(modality)
            logger.info("applying adapter %s@%s", name, version)
            adapted = self._apply(base, adapter)
            if adapted is base:
                raise RuntimeError("the adapter was applied to the shared encoder")
            return adapted

        return self._encoders.get((modality, name, version), load)

    def entries(self) -> list[tuple[str, str, str]]:
        """Modality, name and version of all entries, the one used last at the end."""
        return self._encoders.keys()

    def invalidate(self, name: str | None = None, version: str | None = None) -> None:
        """Drop all entries with this name and version. None stands for any."""
        self._encoders.remove(lambda key: name in (None, key[1]) and version in (None, key[2]))

    def clear(self) -> None:
        self._encoders.clear()
