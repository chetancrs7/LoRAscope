"""The registered adapters and their aliases."""

from typing import Annotated

from fastapi import APIRouter, Query

from lorascope.api.deps import AdapterName, Registry, errors
from lorascope.api.errors import InvalidRequestError
from lorascope.api.schemas import NAME_PATTERN, AdapterSummary, AliasRequest, RunSummary

router = APIRouter(prefix="/adapters", tags=["adapters"])


@router.get(
    "",
    response_model=list[AdapterSummary],
    summary="List all adapters",
    description="One entry per adapter: the version that `latest` stands for, or the highest "
    "version if it has none.",
    responses=errors(502, 503),
)
def list_adapters(registry: Registry) -> list[AdapterSummary]:
    return registry.list_adapters()


@router.get(
    "/{name}",
    response_model=AdapterSummary,
    summary="Get one adapter",
    description="By `version` or by `alias`. Without either, the alias is `latest`.",
    responses=errors(404, 422, 502, 503),
)
def get_adapter(
    registry: Registry,
    name: AdapterName,
    version: Annotated[
        str | None, Query(pattern=r"^[1-9][0-9]{0,8}$", description="Version number")
    ] = None,
    alias: Annotated[
        str | None, Query(pattern=NAME_PATTERN, description="Alias, such as `latest`")
    ] = None,
) -> AdapterSummary:
    if version is not None and alias is not None:
        raise InvalidRequestError("give either version or alias, not both")
    return registry.get_adapter(name, version, alias)


@router.get(
    "/{name}/versions",
    response_model=list[AdapterSummary],
    summary="List the versions of an adapter",
    description="All registered versions, the newest first.",
    responses=errors(404, 422, 502, 503),
)
def list_versions(registry: Registry, name: AdapterName) -> list[AdapterSummary]:
    return registry.list_versions(name)


@router.post(
    "/{name}/alias",
    response_model=AdapterSummary,
    status_code=201,
    summary="Create or move an alias",
    description="Points `alias` to `version`, at once for this API. This is how an adapter is "
    "promoted: `latest` moves the default.",
    responses=errors(404, 422, 502, 503),
)
def set_alias(registry: Registry, name: AdapterName, body: AliasRequest) -> AdapterSummary:
    return registry.set_alias(name, body.version, body.alias)


@router.get(
    "/{name}/runs",
    response_model=list[RunSummary],
    summary="List the runs of an adapter",
    description="The MLflow runs that trained or probed any version of it, the newest first.",
    responses=errors(404, 422, 502, 503),
)
def list_runs(registry: Registry, name: AdapterName) -> list[RunSummary]:
    return registry.list_runs_for_adapter(name)
