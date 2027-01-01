"""Whether the API runs, whether it can work, and what it is."""

import logging
import time
from urllib.parse import urlsplit, urlunsplit

import anyio
import tensorflow as tf
from fastapi import APIRouter, Request, Response

from lorascope.api.deps import DataCorpus, Encoders, Registry, Settings, errors
from lorascope.api.errors import APIError
from lorascope.api.schemas import HealthResponse, ReadinessResponse, VersionResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"], responses=errors())

MLFLOW_TIMEOUT_S = 3


@router.get(
    "/healthz",
    response_model=HealthResponse,
    summary="Whether the process is alive",
    description="Always 200 while the server answers at all. It checks nothing else.",
)
async def healthz(request: Request) -> HealthResponse:
    uptime = time.monotonic() - request.app.state.started
    return HealthResponse(status="ok", uptime_seconds=round(uptime, 3))


@router.get(
    "/readyz",
    response_model=ReadinessResponse,
    summary="Whether the API can answer requests",
    description="200 if MLflow answers, the data manifest is valid, and the encoder weights are "
    "there. Otherwise 503, with the same fields. Nothing is loaded for this.",
    responses={503: {"model": ReadinessResponse, "description": "Something is missing"}},
)
async def readyz(
    response: Response, registry: Registry, corpus: DataCorpus, encoders: Encoders
) -> ReadinessResponse:
    details = {}
    try:
        with anyio.fail_after(MLFLOW_TIMEOUT_S):
            # A thread that still waits for MLflow is left alone, and ends by itself.
            await anyio.to_thread.run_sync(registry.check, abandon_on_cancel=True)
    except TimeoutError:
        details["mlflow"] = f"no answer within {MLFLOW_TIMEOUT_S} seconds"
    except APIError as error:
        details["mlflow"] = error.message
    try:
        await anyio.to_thread.run_sync(corpus.manifest)
    except APIError as error:
        details["manifest"] = error.message
    if not await anyio.to_thread.run_sync(encoders.modalities):
        details["encoder_weights"] = "the encoder weights are not on this server"

    ready = not details
    if not ready:
        logger.warning("not ready: %s", details)
        response.status_code = 503
    return ReadinessResponse(
        status="ready" if ready else "degraded",
        mlflow_reachable="mlflow" not in details,
        manifest_loaded="manifest" not in details,
        encoder_weights_present="encoder_weights" not in details,
        details={**details, "device": device()},
    )


def device() -> str:
    """What TensorFlow computes on."""
    return "GPU" if tf.config.list_physical_devices("GPU") else "CPU"


@router.get(
    "/version",
    response_model=VersionResponse,
    summary="Versions of the code and the encoder",
    description="Which code is running, and for which modalities it has encoder weights.",
)
def version(settings: Settings, encoders: Encoders) -> VersionResponse:
    return VersionResponse(
        api_version=settings.api_version,
        git_sha=settings.git_sha,
        git_dirty=settings.git_dirty,
        encoder_repo_sha=settings.encoder_repo_sha,
        encoder_weights=encoders.modalities(),
        mlflow_tracking_uri=without_password(settings.tracking_uri),
    )


def without_password(uri: str) -> str:
    parts = urlsplit(uri)
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2])) if "@" in uri else uri
