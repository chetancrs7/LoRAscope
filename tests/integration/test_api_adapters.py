"""The registered adapters over HTTP, with a real MLflow store in a folder."""

import json
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from lorascope.api.app import create_app
from lorascope.api.cache import WEIGHTS_FILE
from lorascope.lora import LoRAAdapter
from tests.api_tools import ONE, TWO, ZERO, small_world
from tests.small_encoder import write_checkpoint
from tests.training_tools import subprocess_environment

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return small_world(tmp_path_factory.mktemp("world"))


@pytest.fixture
def client(world):
    store = MlflowClient(tracking_uri=world.settings.tracking_uri)
    store.set_registered_model_alias(ONE, "newest", "2")
    with TestClient(create_app(world.settings)) as client:
        yield client


def get(client, path, status=200, **params):
    response = client.get(path, params=params)
    assert response.status_code == status, response.text
    return response.json()


def test_list(client):
    found = get(client, "/adapters")
    assert [(a["name"], a["version"]) for a in found] == [(ONE, "2"), (TWO, "1"), (ZERO, "1")]


def test_descriptions_are_right(client, world):
    for (name, version), adapter in world.adapters.items():
        found = get(client, f"/adapters/{name}", version=version)
        assert (found["modality"], found["rank"], found["alpha"]) == ("eeg", 2, 4)
        assert found["total_params"] == adapter.total_params()
        assert found["byte_size"] == adapter.byte_size()
        assert found["encoder_sha"] == adapter.encoder_sha
        assert found["encoder_repo_sha"] == adapter.encoder_repo_sha
        assert found["config_hash"] == adapter.training_metadata["config_hash"]
        assert found["tags"] == {"adapter_name": adapter.name}


def test_promote_an_adapter(client, world):
    assert get(client, f"/adapters/{ONE}")["version"] == "2"
    response = client.post(f"/adapters/{ONE}/alias", json={"version": "1", "alias": "latest"})
    assert response.status_code == 201
    assert (response.json()["version"], response.json()["aliases"]) == ("1", ["newest"])
    for params in ({}, {"alias": "latest"}, {"alias": "newest"}):
        assert get(client, f"/adapters/{ONE}", **params)["version"] == "1"
    assert get(client, "/adapters")[0]["version"] == "1"
    store = MlflowClient(tracking_uri=world.settings.tracking_uri)
    assert str(store.get_model_version_by_alias(ONE, "newest").version) == "1"


def test_a_new_alias(client):
    body = {"version": "1", "alias": "production"}
    assert client.post(f"/adapters/{ONE}/alias", json=body).json()["aliases"] == ["production"]
    assert get(client, f"/adapters/{ONE}", alias="production")["version"] == "1"
    assert get(client, f"/adapters/{ONE}")["version"] == "2"


@pytest.mark.parametrize(
    ("name", "body", "status"),
    [
        (ONE, {"version": "9", "alias": "latest"}, 404),
        ("zzz", {"version": "1", "alias": "latest"}, 404),
        (ONE, {"version": "1", "alias": "v2"}, 422),  # MLflow reserves such names
        (ONE, {"version": "1"}, 422),
        (ONE, {"version": "1", "alias": "x", "force": True}, 422),
    ],
)
def test_aliases_that_cannot_be_set(client, name, body, status):
    response = client.post(f"/adapters/{name}/alias", json=body)
    assert response.status_code == status
    assert set(response.json()) == {"error", "code", "request_id", "details"}


def test_versions(client):
    found = get(client, f"/adapters/{ONE}/versions")
    assert [(a["version"], "newest" in a["aliases"]) for a in found] == [("2", True), ("1", False)]
    get(client, "/adapters/zzz/versions", 404)


def test_what_does_not_exist(client):
    assert "no adapter 'zzz'" in get(client, "/adapters/zzz", 404)["error"]
    assert "newest" in get(client, f"/adapters/{ONE}", 404, alias="zzz")["details"]["aliases"]
    get(client, f"/adapters/{ONE}", 404, version="9")
    get(client, f"/adapters/{ONE}", 422, version="1", alias="latest")
    get(client, "/adapters/zzz/runs", 404)


def test_runs(client, world):
    runs = get(client, f"/adapters/{ONE}/runs")
    assert [run["run_name"] for run in runs] == ["one-b", "one-a"]
    assert runs[0] == get(client, f"/runs/{get(client, f'/adapters/{ONE}')['run_id']}")
    assert runs[0]["metrics"] == {"final_loss": 0.5}
    assert runs[0]["tags"]["adapter_name"] == "one-b"
    assert not any(tag.startswith("mlflow.") for tag in runs[0]["tags"])


def test_an_adapter_for_other_weights(world, tmp_path):
    """The server has an encoder that the adapters were not made for."""
    weights = tmp_path / WEIGHTS_FILE
    weights.parent.mkdir()
    write_checkpoint(weights, "eeg")
    app = create_app(world.settings.model_copy(update={"encoder_weights_dir": tmp_path}))

    def other_weights(name, version):
        adapter = LoRAAdapter.load(app.state.registry.get_adapter_dir(name, version))
        return adapter.model_copy(update={"encoder_revision": "1" * 40})

    app.state.adapter_cache._load_adapter = other_weights
    body = {"adapter_a": {"name": ONE}, "condition": {"name": "rest"}}
    response = TestClient(app).post("/probes/cka", json=body)
    assert response.status_code == 409 and response.json()["code"] == "conflict"


def test_the_command_starts_a_server(world, tmp_path):
    """Also if MLflow is down: it lives, but is not ready."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    settings = world.settings.model_copy(
        update={"host": "127.0.0.1", "port": port, "tracking_uri": "http://127.0.0.1:9"}
    )
    variables = {f"LORASCOPE_{k.upper()}": str(v) for k, v in settings.model_dump().items()}
    with (tmp_path / "log").open("w") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "lorascope.api"],
            env={**subprocess_environment(), **variables, "CUDA_VISIBLE_DEVICES": "-1"},
            cwd=tmp_path,
            stderr=log,
        )
    try:
        for _ in range(120):
            try:
                answer = urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5)
                break
            except urllib.error.URLError:
                assert server.poll() is None, (tmp_path / "log").read_text()
                time.sleep(0.5)
        assert answer.status == 200 and json.load(answer)["status"] == "ok"
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=10)
        assert caught.value.code == 503
        assert json.load(caught.value)["mlflow_reachable"] is False
    finally:
        server.send_signal(signal.SIGINT)
        server.wait(20)
    lines = [line for line in (tmp_path / "log").read_text().splitlines() if line.startswith("{")]
    entries = [json.loads(line) for line in lines]
    requests = [(e["route"], e["status"]) for e in entries if e["msg"] == "request"]
    assert requests[-2:] == [("/healthz", 200), ("/readyz", 503)]
