"""A client for the REST API of TensorFlow Serving."""

import os
import time
from collections.abc import Mapping
from types import TracebackType
from typing import Any, Self

import httpx2
import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float32]

#: The address inside the Compose network. ``TFSERVING_BASE_URL`` replaces it.
DEFAULT_URL = "http://tfserving:8501"


class TFServingError(RuntimeError):
    """TensorFlow Serving cannot be reached, or refused a request."""


class TFServingClient:
    """Asks TensorFlow Serving for the outputs of an encoder.

    Requests have the column format, ``{"inputs": {"inputs": …, "channel_positions": …}}``, and
    not the row format with ``instances``. The outer ``inputs`` is the keyword of the REST API,
    and the inner names are those of the signature. Answers are ``{"outputs": …}``.
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        url = base_url or os.environ.get("TFSERVING_BASE_URL") or DEFAULT_URL
        self._http = httpx2.Client(base_url=url, timeout=timeout_s, transport=transport)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def versions(self, model_name: str) -> dict[int, str]:
        """The state of every version that the server knows, such as ``AVAILABLE``.

        Empty if it does not know the model.
        """
        try:
            response = self._http.get(f"/v1/models/{model_name}")
        except httpx2.HTTPError as error:
            raise TFServingError(f"TensorFlow Serving cannot be reached: {error!r}") from error
        if response.status_code == httpx2.codes.NOT_FOUND:
            return {}
        entries = self._content(response).get("model_version_status", [])
        return {int(entry["version"]): str(entry["state"]) for entry in entries}

    def is_ready(self, model_name: str, version: int | None = None) -> bool:
        """Whether the server can answer for the model, or for one version of it."""
        try:
            versions = self.versions(model_name)
        except TFServingError:
            return False
        ready = [number for number, state in versions.items() if state == "AVAILABLE"]
        return bool(ready) if version is None else version in ready

    def wait_ready(
        self, model_name: str, timeout_s: float = 120.0, version: int | None = None
    ) -> float:
        """Wait for ``is_ready``, and return the seconds that it took. ``TimeoutError`` if it
        takes longer than ``timeout_s``."""
        start = time.monotonic()
        while not self.is_ready(model_name, version):
            if time.monotonic() - start >= timeout_s:
                wanted = model_name if version is None else f"{model_name} version {version}"
                raise TimeoutError(f"{wanted} is not available after {timeout_s:g} s")
            time.sleep(0.5)
        return time.monotonic() - start

    def predict(
        self, model_name: str, inputs: Array | Mapping[str, Array], version: int | None = None
    ) -> Array:
        """The ``(batch, tokens, dim)`` outputs for a signal, or for a mapping with ``inputs`` and
        ``channel_positions``. ``version`` is by default the newest one that is loaded."""
        given = inputs if isinstance(inputs, Mapping) else {"inputs": inputs}
        arrays = {name: np.asarray(value, np.float32) for name, value in given.items()}
        for name, array in arrays.items():
            if not np.isfinite(array).all():  # JSON has no such numbers
                raise ValueError(f"{name} has values that are not finite")
        path = f"/v1/models/{model_name}"
        if version is not None:
            path += f"/versions/{version}"
        body = {"inputs": {name: array.tolist() for name, array in arrays.items()}}
        try:
            response = self._http.post(f"{path}:predict", json=body)
        except httpx2.HTTPError as error:
            raise TFServingError(f"TensorFlow Serving cannot be reached: {error!r}") from error
        return np.asarray(self._content(response)["outputs"], np.float32)

    @staticmethod
    def _content(response: httpx2.Response) -> dict[str, Any]:
        try:
            content = response.json()
        except ValueError:
            content = {}
        if response.is_error or not isinstance(content, dict):
            reason = content.get("error") if isinstance(content, dict) else None
            reason = reason or response.text[:200]
            raise TFServingError(f"TensorFlow Serving answered {response.status_code}: {reason}")
        return content
