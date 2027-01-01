"""Errors with a fixed JSON shape, ``ErrorResponse``, for every way a request can fail."""

import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, ClassVar

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from lorascope.api.schemas import ErrorResponse

logger = logging.getLogger(__name__)


class APIError(Exception):
    """An error that the caller gets to read. ``details`` must be valid JSON."""

    status: ClassVar[int]
    code: ClassVar[str]

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class NotFoundError(APIError):
    status, code = 404, "not_found"


class ConflictError(APIError):
    status, code = 409, "conflict"


class TooLargeError(APIError):
    status, code = 413, "too_large"


class InvalidRequestError(APIError):
    """The request is well-formed, but asks for something that is impossible."""

    status, code = 422, "invalid_request"


class UnsupportedLayerError(InvalidRequestError):
    code = "unsupported_layer"


class UpstreamError(APIError):
    """MLflow answered, but not with something usable."""

    status, code = 502, "upstream_error"


class NotReadyError(APIError):
    """Something that the API needs is missing or cannot be reached right now."""

    status, code = 503, "not_ready"


def register_exception_handlers(app: FastAPI, request_id_header: str) -> None:
    def respond(
        request: Request,
        status: int,
        code: str,
        message: str,
        details: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        body = ErrorResponse(
            error=message, code=code, request_id=request_id, details=dict(details or {}) or None
        )
        # An unexpected error is answered outside the middleware that adds this header.
        ids = {request_id_header: request_id} if request_id else {}
        return JSONResponse(body.model_dump(mode="json"), status, {**(headers or {}), **ids})

    @app.exception_handler(APIError)
    async def _api_error(request: Request, error: APIError) -> JSONResponse:
        return respond(request, error.status, error.code, error.message, error.details)

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, error: HTTPException) -> JSONResponse:
        code = HTTPStatus(error.status_code).phrase.lower().replace(" ", "_")
        return respond(request, error.status_code, code, str(error.detail), headers=error.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
        # Without the input, which could be long, and is known to the caller.
        fields = [
            {"field": ".".join(map(str, entry["loc"])), "message": entry["msg"]}
            for entry in error.errors()
        ]
        message = "; ".join(f"{entry['field']}: {entry['message']}" for entry in fields)
        return respond(request, 422, "validation_error", message, {"fields": fields})

    @app.exception_handler(Exception)
    async def _unexpected_error(request: Request, error: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.error("unexpected error", exc_info=error, extra={"request_id": request_id})
        return respond(request, 500, "internal_error", "an unexpected error happened")
