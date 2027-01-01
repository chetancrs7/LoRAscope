"""What the routes share. ``create_app`` puts these objects into ``app.state``."""

import asyncio
from collections.abc import Callable
from typing import Annotated, Any, cast

from fastapi import Depends, Path, Request
from starlette.concurrency import run_in_threadpool

from lorascope.api.cache import AdapterCache, EncoderCache
from lorascope.api.corpus import Corpus
from lorascope.api.probing import RESULT_ID, ProbeService
from lorascope.api.registry import AdapterRegistryClient
from lorascope.api.schemas import NAME_PATTERN, ErrorResponse
from lorascope.api.settings import APISettings


def get_settings_dep(request: Request) -> APISettings:
    return cast(APISettings, request.app.state.settings)


def get_encoder_cache(request: Request) -> EncoderCache:
    return cast(EncoderCache, request.app.state.encoder_cache)


def get_adapter_cache(request: Request) -> AdapterCache:
    return cast(AdapterCache, request.app.state.adapter_cache)


def get_registry(request: Request) -> AdapterRegistryClient:
    return cast(AdapterRegistryClient, request.app.state.registry)


def get_corpus(request: Request) -> Corpus:
    return cast(Corpus, request.app.state.corpus)


def get_probe_runner(request: Request) -> ProbeService:
    return cast(ProbeService, request.app.state.probe_service)


class ComputeQueue:
    """Runs heavy work in a thread, one piece at a time.

    Requests wait for their turn here and not in the threads, of which there are only 40.
    Otherwise many waiting probes would also block all the quick endpoints.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def run[T, R](self, function: Callable[[T], R], argument: T) -> R:
        async with self._lock:
            return await run_in_threadpool(function, argument)


def get_compute_queue(request: Request) -> ComputeQueue:
    return cast(ComputeQueue, request.app.state.compute_queue)


Settings = Annotated[APISettings, Depends(get_settings_dep)]
Encoders = Annotated[EncoderCache, Depends(get_encoder_cache)]
Registry = Annotated[AdapterRegistryClient, Depends(get_registry)]
DataCorpus = Annotated[Corpus, Depends(get_corpus)]
Probes = Annotated[ProbeService, Depends(get_probe_runner)]
Queue = Annotated[ComputeQueue, Depends(get_compute_queue)]

AdapterName = Annotated[str, Path(pattern=NAME_PATTERN, description="Name of the registered model")]
# MLflow's IDs of runs look the same as the API's IDs of results.
RunID = Annotated[str, Path(pattern=RESULT_ID, description="ID of an MLflow run")]
ResultID = Annotated[str, Path(pattern=RESULT_ID, description="From a probe's response")]

_MEANINGS = {
    404: "The adapter, condition, run or file does not exist",
    409: "The adapter does not fit the encoder weights of this server",
    413: "The file is too large: get it from MLflow directly",
    422: "The request is not valid",
    500: "Unexpected error",
    502: "MLflow answered, but not with something usable",
    503: "MLflow, the data or the encoder weights are not available right now",
}


def errors(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """Describes the errors of a route in the OpenAPI schema."""
    return {
        status: {"model": ErrorResponse, "description": _MEANINGS[status]}
        for status in sorted({*statuses, 500})
    }


#: The schema of a response that is a file.
BINARY: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "The content of the file",
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }
}
