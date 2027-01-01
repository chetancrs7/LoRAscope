"""A request for layers that the encoder does not have is told which ones it has."""

import pytest
from fastapi.testclient import TestClient

from lorascope.api.app import create_app
from tests.api_tools import ONE, TWO, small_world

pytestmark = pytest.mark.integration

CONDITION = {"name": "rest"}
REQUESTS = {
    "/probes/cka": {"adapter_a": {"name": ONE}, "condition": CONDITION},
    "/probes/compare": {
        "adapter_a": {"name": ONE},
        "adapter_b": {"name": TWO},
        "condition": CONDITION,
    },
    "/probes/run": {"adapter": {"name": ONE}, "condition": CONDITION},
}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return small_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def client(world):
    with TestClient(create_app(world.settings)) as client:
        yield client


def post(client, path, **values):
    return client.post(path, json={**REQUESTS[path], **values})


@pytest.mark.parametrize("path", REQUESTS)
def test_unknown_layers(client, world, path):
    names = ["output", "block_99/mlp", "nope"]
    chosen = {"probe_config": {"layer_names": names}} if path.endswith("run") else {}
    response = post(client, path, **(chosen or {"layer_names": names}))
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "unsupported_layer"
    assert body["details"] == {"valid_layers": list(world.encoder.layer_names)}
    assert "block_99/mlp" in body["error"] and "nope" in body["error"]
    assert "'output'" not in body["error"]


@pytest.mark.parametrize("path", REQUESTS)
def test_every_valid_layer_is_accepted(client, world, path):
    names = list(world.encoder.layer_names)
    chosen = {"probe_config": {"layer_names": names}} if path.endswith("run") else {}
    response = post(client, path, **(chosen or {"layer_names": names}))
    assert response.status_code == 200, response.text


def test_blocks_that_cannot_be_ablated(client):
    settings = {"layer_ablation": {"enabled": True, "layer_indices": [0, 7]}}
    response = post(client, "/probes/run", probe_config=settings)
    assert response.status_code == 422
    assert response.json()["details"] == {"valid_indices": [-1, 0, 1]}
