"""What holds for the whole API: its schema, errors, request IDs, logs and metrics."""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lorascope.api.app import create_app
from lorascope.api.errors import APIError, NotFoundError
from lorascope.api.middleware import JSONFormatter, configure_logging
from lorascope.api.registry import mlflow_errors
from lorascope.api.schemas import CKAResponse
from lorascope.api.settings import APISettings
from tests.api_tools import api_settings

pytestmark = pytest.mark.unit

ENDPOINTS = {
    "GET /healthz": "HealthResponse",
    "GET /readyz": "ReadinessResponse",
    "GET /version": "VersionResponse",
    "GET /adapters": "AdapterSummary",
    "GET /adapters/{name}": "AdapterSummary",
    "GET /adapters/{name}/versions": "AdapterSummary",
    "POST /adapters/{name}/alias": "AdapterSummary",
    "GET /adapters/{name}/runs": "RunSummary",
    "POST /probes/cka": "CKAResponse",
    "POST /probes/compare": "CompareResponse",
    "POST /probes/run": "RunProbeResponse",
    "GET /runs/{run_id}": "RunSummary",
    "GET /runs/{run_id}/probes": "ProbeMetricsResponse",
    "GET /runs/{run_id}/artifacts": "ArtifactResponse",
    # These answer with a file, or with text for Prometheus.
    "GET /runs/{run_id}/artifacts/{path}": None,
    "GET /api/artifacts/{result_id}/{name}": None,
    "GET /metrics": None,
}
CKA = {"adapter_a": {"name": "one"}, "condition": {"name": "rest"}}


@pytest.fixture
def app(tmp_path):
    return create_app(api_settings(tmp_path))


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def schema(app):
    return app.openapi()


def operations(schema):
    return {
        f"{method.upper()} {path}": operation
        for path, methods in schema["paths"].items()
        for method, operation in methods.items()
    }


def test_endpoints(schema):
    found = operations(schema)
    assert set(found) == set(ENDPOINTS)
    for name, model in ENDPOINTS.items():
        operation = found[name]
        assert len(operation["tags"]) == 1 and operation["summary"], name
        if model is not None:
            assert operation["description"], name
            success = "201" if name.endswith("/alias") else "200"
            content = operation["responses"][success]["content"]["application/json"]["schema"]
            reference = content.get("items", content)["$ref"]
            assert reference.rpartition("/")[2] == model, name


def test_tags(schema):
    used = {tag for operation in operations(schema).values() for tag in operation["tags"]}
    assert (
        used == {tag["name"] for tag in schema["tags"]} == {"health", "adapters", "probes", "runs"}
    )
    assert all(tag["description"] for tag in schema["tags"])


def test_every_error_has_the_same_form(schema):
    assert "HTTPValidationError" not in schema["components"]["schemas"]
    for name, operation in operations(schema).items():
        for status, response in operation["responses"].items():
            if int(status) >= 400 and (name, status) != ("GET /readyz", "503"):
                content = response["content"]["application/json"]["schema"]
                assert content["$ref"].endswith("/ErrorResponse"), (name, status)


def test_requests_are_closed_and_hold_no_signals(schema):
    """No request has a field for arrays of numbers, and none accepts unknown fields."""
    models = schema["components"]["schemas"]
    bodies = [o["requestBody"] for o in operations(schema).values() if "requestBody" in o]
    assert len(bodies) == 4
    waiting = [body["content"]["application/json"]["schema"] for body in bodies]
    seen = set()
    while waiting:
        value = waiting.pop()
        if isinstance(value, list):
            waiting += value
        elif isinstance(value, dict):
            assert not (value.get("type") == "array" and value["items"].get("type") == "number")
            if "$ref" in value and (name := value["$ref"].rpartition("/")[2]) not in seen:
                seen.add(name)
                assert models[name]["additionalProperties"] is False, name
                waiting.append(models[name])
            waiting += value.values()
    assert {"ConditionRef", "AdapterRef", "ProbeConfig", "AliasRequest"} <= seen


def assert_error(response, status, code):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error", "code", "request_id", "details"}
    assert body["code"] == code and body["error"]
    assert body["request_id"] == response.headers["X-Request-ID"]
    return body


def test_errors_of_the_framework(client):
    assert_error(client.get("/nothing"), 404, "not_found")
    wrong_method = client.delete("/adapters")
    assert_error(wrong_method, 405, "method_not_allowed")
    assert "GET" in wrong_method.headers["Allow"]


def test_an_invalid_request_lists_the_fields(client):
    body = {**CKA, "kernel": "poly", "signal": [[0.123456]]}
    found = assert_error(client.post("/probes/cka", json=body), 422, "validation_error")
    assert [entry["field"] for entry in found["details"]["fields"]] == [
        "body.kernel",
        "body.signal",
    ]
    assert "body.kernel" in found["error"] and "0.123456" not in json.dumps(found)
    assert_error(client.post("/probes/cka", content=b"{"), 422, "validation_error")
    assert_error(client.get("/runs/nope"), 422, "validation_error")
    assert_error(client.get("/adapters/a%27b"), 422, "validation_error")


@pytest.mark.parametrize("error", APIError.__subclasses__(), ids=lambda error: error.__name__)
def test_errors_of_the_api(app, client, error):
    def fail(*arguments):
        raise error("message", number=1)

    app.state.registry.list_adapters = fail
    body = assert_error(client.get("/adapters"), error.status, error.code)
    assert (body["error"], body["details"]) == ("message", {"number": 1})


def test_an_unexpected_error_tells_nothing(app, client, caplog):
    def fail():
        raise RuntimeError("a secret")

    app.state.registry.list_adapters = fail
    response = client.get("/adapters", headers={"X-Request-ID": "id-1"})
    body = assert_error(response, 500, "internal_error")
    assert "secret" not in response.text and body["request_id"] == "id-1"
    [record] = [r for r in caplog.records if r.name == "lorascope.api.errors"]
    entry = json.loads(JSONFormatter().format(record))
    assert entry["request_id"] == "id-1" and "a secret" in entry["traceback"]


def test_mlflow_is_down(tmp_path):
    client = TestClient(create_app(api_settings(tmp_path, tracking_uri="http://127.0.0.1:9")))
    for response in (client.get("/adapters"), client.get(f"/runs/{'a' * 32}")):
        body = assert_error(response, 503, "not_ready")
        assert "127.0.0.1" not in body["error"]
    assert client.get("/readyz").status_code == 503


def test_request_ids(client):
    given = client.get("/healthz", headers={"X-Request-ID": "abc-123"})
    assert given.headers["X-Request-ID"] == "abc-123"
    for value in ("", "x" * 129, "a b", '{"a":1}'):
        other = client.get("/healthz", headers={"X-Request-ID": value}).headers["X-Request-ID"]
        assert len(other) == 36 and other != value


def test_the_id_reaches_the_threads(app, client):
    def fail():
        with mlflow_errors():
            raise NotFoundError(str(JSONFormatter().format(logging.makeLogRecord({}))))

    app.state.registry.list_adapters = fail
    body = client.get("/adapters", headers={"X-Request-ID": "id-2"}).json()
    assert json.loads(body["error"])["request_id"] == "id-2"


def test_logs(client, caplog):
    caplog.set_level(logging.DEBUG)
    client.post("/probes/cka", json={**CKA, "layer_names": ["secret"], "kernel": "poly"})
    client.get("/adapters/secret?alias=secret")
    records = [r for r in caplog.records if r.name == "lorascope.api.middleware"]
    entries = [json.loads(JSONFormatter().format(record)) for record in records]
    assert [(e["method"], e["route"], e["status"]) for e in entries] == [
        ("POST", "/probes/cka", 422),
        ("GET", "/adapters/{name}", 404),
    ]
    for entry in entries:
        assert set(entry) >= {"ts", "level", "logger", "msg", "request_id", "duration_ms"}
        assert "secret" not in json.dumps(entry)


def test_all_packages_log_json(capsys, monkeypatch):
    names = (None, "absl", "mlflow", "tensorflow", "uvicorn.error")
    loggers = [logging.getLogger(name) for name in names]
    for logger in loggers:  # restored after the test
        monkeypatch.setattr(logger, "handlers", [logging.StreamHandler()])
        monkeypatch.setattr(logger, "propagate", logger.propagate)
        monkeypatch.setattr(logger, "level", logging.NOTSET)
    loggers[-1].handlers = []  # as with log_config=None
    configure_logging("warning")
    for logger in loggers:
        logger.warning("careful")
        logger.info("not shown")
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [line["logger"] for line in lines] == ["root", *names[1:]]
    assert {line["msg"] for line in lines} == {"careful"}


def test_metrics(client):
    client.get("/healthz")
    client.get("/adapters/one")
    text = client.get("/metrics").text
    lines = [line for line in text.splitlines() if line.startswith("http_request_duration_seconds")]
    assert 'http_request_duration_seconds_count{handler="/healthz",method="GET"} 1.0' in lines
    assert any('handler="/adapters/{name}"' in line for line in lines)
    assert any('le="120.0"' in line for line in lines)
    assert 'http_requests_total{handler="/adapters/{name}",method="GET",status="404"} 1.0' in text
    described = client.get("/openapi.json").json()["paths"]["/metrics"]["get"]
    assert list(described["responses"]["200"]["content"]) == ["text/plain"]


def test_waiting_probes_do_not_block_other_requests(app):
    """There are more of them than the server has threads, and they run one at a time."""
    running, most, release = 0, 0, threading.Event()

    def slow(request):
        nonlocal running, most
        running += 1
        most = max(most, running)
        release.wait(20)
        running -= 1
        return CKAResponse(
            adapter_a="a", adapter_b=None, condition="c", per_layer={}, matrix=[], layer_order=[]
        )

    app.state.probe_service.cka = slow
    with TestClient(app) as client, ThreadPoolExecutor(60) as pool:
        probes = [pool.submit(client.post, "/probes/cka", json=CKA) for _ in range(50)]
        try:
            assert pool.submit(client.get, "/version").result(10).status_code == 200
            assert not any(probe.done() for probe in probes)
        finally:
            release.set()
        assert {probe.result(20).status_code for probe in probes} == {200}
    assert most == 1


def test_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))  # one default comes from a file in ~/refs
    for name, value in (("PORT", "9000"), ("GIT_DIRTY", "true"), ("MANIFEST_PATH", "/x/m.json")):
        monkeypatch.setenv(f"LORASCOPE_{name}", value)
    (tmp_path / ".env").write_text("LORASCOPE_PORT=1\nLORASCOPE_LOG_LEVEL=debug\nOTHER=1\n")
    settings = APISettings()
    assert (settings.port, settings.git_dirty, settings.log_level) == (9000, True, "debug")
    assert settings.manifest_path == Path("/x/m.json") and settings.max_batch_size == 32
