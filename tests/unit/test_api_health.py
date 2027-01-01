"""/healthz, /readyz and /version, with everything behind them replaced."""

import time

import pytest
from fastapi.testclient import TestClient

from lorascope.api.app import create_app
from lorascope.api.cache import WEIGHTS_FILE
from lorascope.api.errors import NotReadyError
from lorascope.api.routes_health import without_password
from tests.api_tools import api_settings, write_corpus
from tests.small_encoder import write_checkpoint

pytestmark = pytest.mark.unit


def unreachable():
    raise NotReadyError("MLflow cannot be reached")


@pytest.fixture
def app(tmp_path):
    """Everything is there, but MLflow is only said to be."""
    write_corpus(tmp_path)
    weights = tmp_path / "weights" / WEIGHTS_FILE
    weights.parent.mkdir(parents=True)
    write_checkpoint(weights, "eeg")
    app = create_app(api_settings(tmp_path, tracking_uri="http://user:secret@127.0.0.1:9"))
    app.state.registry.check = lambda: None
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


def test_healthz_checks_nothing(tmp_path):
    app = create_app(api_settings(tmp_path, tracking_uri="http://127.0.0.1:9"))
    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and 0 <= body["uptime_seconds"] < 60


def test_ready(client, app):
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body.pop("details")["device"] in ("CPU", "GPU")
    assert body == {
        "status": "ready",
        "mlflow_reachable": True,
        "manifest_loaded": True,
        "encoder_weights_present": True,
    }
    assert app.state.encoder_cache._encoders.keys() == []  # no encoder was loaded


def degraded(client, field, detail):
    response = client.get("/readyz")
    assert response.status_code == 503
    body = response.json()
    fields = ("mlflow_reachable", "manifest_loaded", "encoder_weights_present")
    assert {name: body[name] for name in fields} == {name: name != field for name in fields}
    assert body["status"] == "degraded" and set(body["details"]) == {detail, "device"}


def test_mlflow_cannot_be_reached(client, app):
    app.state.registry.check = unreachable
    degraded(client, "mlflow_reachable", "mlflow")


def test_mlflow_does_not_answer(client, app, monkeypatch):
    monkeypatch.setattr("lorascope.api.routes_health.MLFLOW_TIMEOUT_S", 0.1)
    app.state.registry.check = lambda: time.sleep(1)
    degraded(client, "mlflow_reachable", "mlflow")


@pytest.mark.parametrize("content", [None, "{}", "not JSON"])
def test_manifest_is_missing_or_invalid(client, tmp_path, content):
    file = tmp_path / "data/manifest.json"
    file.unlink()
    if content is not None:
        file.write_text(content)
    degraded(client, "manifest_loaded", "manifest")


def test_weights_are_missing(client, tmp_path):
    (tmp_path / "weights" / WEIGHTS_FILE).unlink()
    degraded(client, "encoder_weights_present", "encoder_weights")


def test_version(client):
    response = client.get("/version")
    assert response.status_code == 200
    assert response.json() == {
        "api_version": "0.1.0",
        "git_sha": "abc",
        "git_dirty": False,
        "encoder_repo_sha": "def",
        "encoder_weights": ["eeg"],
        "mlflow_tracking_uri": "http://127.0.0.1:9",
    }


def test_passwords_are_not_shown():
    assert without_password("postgresql://a:b@host:5/db?x=1") == "postgresql://host:5/db?x=1"
    for uri in ("file:./mlruns", "sqlite:///mlflow.db", "http://localhost:5000"):
        assert without_password(uri) == uri
