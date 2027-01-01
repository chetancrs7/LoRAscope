"""Request IDs, logs as JSON lines, and metrics for Prometheus."""

import json
import logging
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import CollectorRegistry, GCCollector, PlatformCollector, ProcessCollector
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

#: The ID of the request that the current thread or task works on.
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

#: IDs from clients end up in logs and in MLflow, so they must be short and plain.
VALID_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
#: What a log record can have besides its message.
LOG_FIELDS = ("route", "method", "status", "duration_ms")
#: In seconds. A probe takes between one second and a few minutes.
LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)


class RequestIDMiddleware:
    """Gives every request an ID: the one in its header, or else a new one."""

    def __init__(self, app: ASGIApp, header: str) -> None:
        self.app = app
        self.header = header

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get(self.header, "")
        value = given if VALID_ID.fullmatch(given) else str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = value

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[self.header] = value
            await send(message)

        token = request_id.set(value)
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            request_id.reset(token)


class TimingMiddleware:
    """Logs the route, status and duration of every request, but never its content.

    The histogram of the durations comes from ``instrument``.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status, start = 500, time.perf_counter()

        async def send_and_note(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note)
        finally:
            fields = {
                # The pattern and not the path, in which a caller could write anything.
                "route": getattr(scope.get("route"), "path", None),
                "method": scope["method"],
                "status": status,
                "duration_ms": round((time.perf_counter() - start) * 1000, 1),
            }
            logger.info("request", extra=fields)


class JSONFormatter(logging.Formatter):
    """One JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or request_id.get(),
            **{name: getattr(record, name) for name in LOG_FIELDS if hasattr(record, name)},
        }
        if record.exc_info:
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def configure_logging(level: str) -> None:
    """Send the logs of all packages to stderr, as JSON lines."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JSONFormatter())
    logging.basicConfig(level=level.upper(), handlers=[handler], force=True)
    for name in ("absl", "mlflow", "tensorflow"):  # these write plain text by themselves
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True


def instrument(app: FastAPI) -> None:
    """Measure every request, and serve the results at ``/metrics``."""
    # A registry of its own allows several apps in one process, as in the tests.
    registry = CollectorRegistry()
    for collector in (ProcessCollector, PlatformCollector, GCCollector):
        collector(registry=registry)
    Instrumentator(
        should_group_status_codes=False, excluded_handlers=["/metrics"], registry=registry
    ).instrument(app, latency_lowr_buckets=LATENCY_BUCKETS).expose(
        app,
        endpoint="/metrics",
        tags=["health"],
        summary="Metrics for Prometheus",
        response_class=PlainTextResponse,  # for the OpenAPI schema
    )
