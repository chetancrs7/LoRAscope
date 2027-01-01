"""Runs in MLflow, their probe metrics and their files."""

from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Query
from fastapi.responses import Response

from lorascope.api.deps import BINARY, Registry, RunID, errors
from lorascope.api.registry import content_type
from lorascope.api.routes_probes import FILE_HEADERS
from lorascope.api.schemas import ArtifactResponse, ProbeMetricsResponse, RunSummary

router = APIRouter(prefix="/runs/{run_id}", tags=["runs"])


@router.get(
    "",
    response_model=RunSummary,
    summary="Get one run",
    description="A training run, or a run that a probe with `log_to_mlflow` created.",
    responses=errors(404, 422, 502, 503),
)
def get_run(registry: Registry, run_id: RunID) -> RunSummary:
    return registry.get_run(run_id)


@router.get(
    "/probes",
    response_model=ProbeMetricsResponse,
    summary="Get the probe results of a run",
    description="The last value and the history of every `probe/` metric, and the files below "
    "`probes/`.",
    responses=errors(404, 422, 502, 503),
)
def get_probes(registry: Registry, run_id: RunID) -> ProbeMetricsResponse:
    return registry.get_probe_metrics(run_id)


@router.get(
    "/artifacts",
    response_model=list[ArtifactResponse],
    summary="List the files of a run",
    description="Those below `probes/`, or with `scope=all` also the adapter and the settings.",
    responses=errors(404, 422, 502, 503),
)
def list_artifacts(
    registry: Registry,
    run_id: RunID,
    scope: Annotated[Literal["probes", "all"], Query(description="Which files")] = "probes",
) -> list[ArtifactResponse]:
    return registry.list_artifacts(run_id, probes_only=scope == "probes")


@router.get(
    "/artifacts/{path:path}",
    response_class=Response,
    summary="Download a file of a run",
    description="Files of more than 50 MB are refused: get them from MLflow directly. A `.pkl` "
    "file can run code when it is opened: only open your own.",
    responses={**BINARY, **errors(404, 413, 422, 502, 503)},
)
def get_artifact(registry: Registry, run_id: RunID, path: str) -> Response:
    content = registry.read_artifact(run_id, path)
    name = quote(path.rpartition("/")[2])
    headers = {**FILE_HEADERS, "Content-Disposition": f"attachment; filename*=UTF-8''{name}"}
    return Response(content, media_type=content_type(path), headers=headers)
