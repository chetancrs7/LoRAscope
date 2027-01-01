"""The client of TensorFlow Serving, with a mocked server."""

import json

import httpx2
import numpy as np
import pytest

from lorascope.serving import client as module
from lorascope.serving.client import TFServingClient, TFServingError

pytestmark = pytest.mark.unit


def make_client(answer, **values):
    """A client whose requests go to ``answer``, and the list of these requests."""
    requests = []

    def handle(request):
        requests.append(request)
        return answer(request) if callable(answer) else answer

    return TFServingClient(
        "http://tfs:1", transport=httpx2.MockTransport(handle), **values
    ), requests


def status(**versions):
    entries = [{"version": v.removeprefix("v"), "state": state} for v, state in versions.items()]
    return httpx2.Response(200, json={"model_version_status": entries})


MISSING = httpx2.Response(404, json={"error": "Could not find any versions of model encoder"})


def test_predict_sends_named_columns():
    outputs = np.arange(12, dtype=np.float32).reshape(1, 3, 4) / 7
    client, requests = make_client(httpx2.Response(200, json={"outputs": outputs.tolist()}))
    signal, positions = np.ones((1, 2, 3)), np.zeros((1, 2, 3), np.float32)
    found = client.predict("encoder", {"inputs": signal, "channel_positions": positions})
    np.testing.assert_array_equal(found, outputs)
    assert found.dtype == np.float32
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == "http://tfs:1/v1/models/encoder:predict"
    assert json.loads(request.content) == {
        "inputs": {"inputs": signal.tolist(), "channel_positions": positions.tolist()}
    }


def test_predict_with_the_signal_alone_and_a_version():
    client, requests = make_client(httpx2.Response(200, json={"outputs": [[[1.0]]]}))
    client.predict("encoder", np.ones((1, 1, 2)), version=3)
    assert requests[0].url.path == "/v1/models/encoder/versions/3:predict"
    assert json.loads(requests[0].content) == {"inputs": {"inputs": [[[1.0, 1.0]]]}}


def test_numbers_arrive_unchanged():
    client, requests = make_client(httpx2.Response(200, json={"outputs": [[[1.0]]]}))
    signal = np.random.default_rng(0).standard_normal((1, 4, 50), np.float32)
    client.predict("encoder", signal)
    sent = np.asarray(json.loads(requests[0].content)["inputs"]["inputs"], np.float32)
    np.testing.assert_array_equal(sent, signal)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_values_that_json_lacks_are_rejected(value):
    client, requests = make_client(MISSING)
    with pytest.raises(ValueError, match="inputs has values that are not finite"):
        client.predict("encoder", np.full((1, 1, 2), value))
    assert not requests


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx2.Response(400, json={"error": "wrong shape"}), "answered 400: wrong shape"),
        (httpx2.Response(502, text="<html>proxy</html>"), "answered 502: <html>proxy"),
        (httpx2.Response(200, json=[1]), "answered 200"),
    ],
)
def test_predict_reports_the_reason(response, message):
    client, _ = make_client(response)
    with pytest.raises(TFServingError, match=message):
        client.predict("encoder", np.ones((1, 1, 2)))


def test_versions_and_is_ready():
    client, requests = make_client(status(v1="END", v2="AVAILABLE", v3="LOADING"))
    assert client.versions("encoder") == {1: "END", 2: "AVAILABLE", 3: "LOADING"}
    assert str(requests[0].url) == "http://tfs:1/v1/models/encoder"
    assert client.is_ready("encoder") and client.is_ready("encoder", 2)
    assert not client.is_ready("encoder", 1) and not client.is_ready("encoder", 3)
    assert not make_client(status(v1="LOADING"))[0].is_ready("encoder")

    client, _ = make_client(MISSING)
    assert client.versions("encoder") == {} and not client.is_ready("encoder")


def test_a_server_that_is_down():
    def refuse(request):
        raise httpx2.ConnectError("refused", request=request)

    client, _ = make_client(refuse)
    assert not client.is_ready("encoder")
    for call in (lambda: client.versions("m"), lambda: client.predict("m", np.ones((1, 1, 1)))):
        with pytest.raises(TFServingError, match="cannot be reached"):
            call()


@pytest.fixture
def clock(monkeypatch):
    """Time that only passes while the client sleeps."""
    now = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    return now


def test_wait_ready(clock):
    answers = iter([MISSING, status(v1="LOADING"), status(v1="AVAILABLE")])
    client, requests = make_client(lambda request: next(answers))
    assert client.wait_ready("encoder") == 1.0
    assert len(requests) == 3


def test_wait_ready_for_a_version(clock):
    answers = iter([status(v1="AVAILABLE"), status(v1="END", v2="AVAILABLE")])
    client, _ = make_client(lambda request: next(answers))
    assert client.wait_ready("encoder", version=2) == 0.5


def test_wait_ready_gives_up(clock):
    client, requests = make_client(MISSING)
    with pytest.raises(TimeoutError, match="encoder version 4 is not available after 3 s"):
        client.wait_ready("encoder", timeout_s=3, version=4)
    assert clock[0] == 103.0 and len(requests) == 7


def test_address(monkeypatch):
    monkeypatch.delenv("TFSERVING_BASE_URL", raising=False)
    with TFServingClient() as client:
        assert str(client._http.base_url).rstrip("/") == "http://tfserving:8501"
    monkeypatch.setenv("TFSERVING_BASE_URL", "http://elsewhere:1")
    with TFServingClient(timeout_s=5) as client:
        assert str(client._http.base_url).rstrip("/") == "http://elsewhere:1"
        assert client._http.timeout.read == 5
    assert client._http.is_closed
