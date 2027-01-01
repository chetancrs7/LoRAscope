"""The running Docker stack over HTTP. ``make test-e2e`` runs this, and CI does not."""

import httpx2
import numpy as np
import pytest

from lorascope.serving.client import TFServingClient
from lorascope.serving.export import read_metadata
from tests.data_tools import ROOT, corpus
from tests.stack_tools import address, require_stack

pytestmark = [pytest.mark.integration, pytest.mark.e2e]


@pytest.fixture(scope="module", autouse=True)
def stack():
    require_stack()


@pytest.fixture(scope="module")
def api():
    with httpx2.Client(base_url=address("API_PORT"), timeout=300) as client:
        yield client


def test_health(api):
    assert api.get("/healthz").json()["status"] == "ok"
    ready = api.get("/readyz")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"
    version = api.get("/version").json()
    assert version["mlflow_tracking_uri"] == "http://mlflow:5000"
    assert len(version["encoder_repo_sha"]) == 40 and "eeg" in version["encoder_weights"]


def test_predict_with_the_frozen_encoder():
    metadata = read_metadata(ROOT / "outputs/serving/encoder_base/1")
    rng = np.random.default_rng(0)
    width = metadata["input_spec"]["channel_positions"]["shape"][-1]
    inputs = {
        "inputs": rng.standard_normal((1, 4, 1000), np.float32),
        "channel_positions": rng.uniform(-0.08, 0.08, (1, 4, width)).astype(np.float32),
    }
    with TFServingClient(address("TFSERVING_REST_PORT")) as serving:
        assert serving.is_ready("encoder_base")
        outputs = serving.predict("encoder_base", inputs)
    assert outputs.shape[0] == 1 and outputs.shape[2] == 128
    assert np.isfinite(outputs).all() and np.abs(outputs).max() > 0.1


def test_adapters_and_cka(api):
    adapters = api.get("/adapters").raise_for_status().json()
    assert adapters, "no adapter is registered"
    adapter = adapters[0]
    condition = next(c.name for c in corpus().conditions if c.modality == adapter["modality"])
    # The plan compares the frozen encoder with itself. The API has no such request, and an
    # adapter with itself is the same check: every layer must agree completely.
    body = {
        "adapter_a": {"name": adapter["name"]},
        "adapter_b": {"name": adapter["name"]},
        "condition": {"name": condition, "batch_size": 4},
    }
    response = api.post("/probes/cka", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(result["per_layer"]) == 13
    np.testing.assert_allclose(np.diag(result["matrix"]), 1, atol=1e-5)


def test_metrics(api):
    text = api.get("/metrics").text
    assert "http_request_duration_seconds_bucket" in text
    found = httpx2.get(f"{address('TFSERVING_REST_PORT')}/monitoring/prometheus/metrics").text
    assert ":tensorflow:serving:request_count" in found


def test_prometheus_reaches_every_target():
    answer = httpx2.get(f"{address('PROMETHEUS_PORT')}/api/v1/targets").json()
    health = {t["labels"]["job"]: t["health"] for t in answer["data"]["activeTargets"]}
    assert health == {"lorascope-api": "up", "tfserving": "up", "prometheus": "up"}
