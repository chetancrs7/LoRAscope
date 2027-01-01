"""Probes on demand, and the files that they write."""

from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.responses import FileResponse

from lorascope.api.deps import BINARY, Probes, Queue, ResultID, errors
from lorascope.api.registry import content_type
from lorascope.api.schemas import (
    CKARequest,
    CKAResponse,
    CompareRequest,
    CompareResponse,
    RunProbeRequest,
    RunProbeResponse,
)

router = APIRouter(tags=["probes"])
#: Files are downloads. A browser must not guess a type and show or run them.
FILE_HEADERS = {"X-Content-Type-Options": "nosniff"}


@router.post(
    "/probes/cka",
    response_model=CKAResponse,
    summary="Compare the layers of two encoders with CKA",
    description="CKA is 1 if two layers hold the same activations up to rotation and scale, and "
    "0 if they have nothing in common. Without `adapter_b`, the adapter is compared with the "
    "frozen encoder.",
    responses=errors(404, 409, 422, 502, 503),
)
async def cka(probes: Probes, queue: Queue, body: CKARequest) -> CKAResponse:
    return await queue.run(probes.cka, body)


@router.post(
    "/probes/compare",
    response_model=CompareResponse,
    summary="Compare two adapters in several ways",
    description="CKA, Procrustes distance, similarity of the weight changes, and optionally "
    "linear probes, all on the same windows, with a summary in words.",
    responses=errors(404, 409, 422, 502, 503),
)
async def compare(probes: Probes, queue: Queue, body: CompareRequest) -> CompareResponse:
    return await queue.run(probes.compare, body)


@router.post(
    "/probes/run",
    response_model=RunProbeResponse,
    summary="Run all probes on one adapter",
    description="The probes that run during training, against the frozen encoder. Nothing is "
    "kept in MLflow unless `log_to_mlflow` is set.",
    responses=errors(404, 409, 422, 502, 503),
)
async def run(probes: Probes, queue: Queue, body: RunProbeRequest) -> RunProbeResponse:
    return await queue.run(probes.run, body)


@router.get(
    "/api/artifacts/{result_id}/{name}",
    response_class=FileResponse,
    summary="Download a file of a probe",
    description="The addresses in `artifacts` of the other responses. Only the newest results "
    "are kept. A `.pkl` file can run code when it is opened: only open your own.",
    responses={**BINARY, **errors(404, 422)},
)
def get_result_file(
    probes: Probes,
    result_id: ResultID,
    name: Annotated[str, Path(pattern=r"^[a-z_]+\.[a-z]+$", description="File name")],
) -> FileResponse:
    path = probes.result_file(result_id, name)
    return FileResponse(path, media_type=content_type(name), filename=name, headers=FILE_HEADERS)
