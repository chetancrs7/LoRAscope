"""Probes over HTTP, with registered adapters that were never trained.

Every test runs on a small random encoder, and also, on the GPU, on the released weights and
recordings of the corpus.
"""

import io
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tensorflow as tf
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from lorascope.api.app import create_app
from lorascope.encoder import Encoder
from lorascope.lora import apply_adapter, lora_layers
from lorascope.probes.activations import default_layers, select_tokens, valid_tokens
from lorascope.probes.cka import cka_matrix
from tests.api_tools import ONE, TWO, ZERO, real_world, small_world
from tests.parity_tools import require_device

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", params=["small", pytest.param("real", marks=pytest.mark.gpu)])
def world(request, tmp_path_factory):
    make = small_world if request.param == "small" else real_world
    return make(tmp_path_factory.mktemp("world"), max_artifact_mb=1)


@pytest.fixture(scope="module")
def client(world):
    with TestClient(create_app(world.settings)) as client:
        yield client


@pytest.fixture
def cka(client, world):
    def post(adapter_a=ONE, adapter_b=None, status=200, condition=None, **values):
        response = client.post(
            "/probes/cka",
            json={
                "adapter_a": {"name": adapter_a} if isinstance(adapter_a, str) else adapter_a,
                "adapter_b": {"name": adapter_b} if isinstance(adapter_b, str) else adapter_b,
                "condition": {"name": world.condition, **(condition or {})},
                **values,
            },
        )
        assert response.status_code == status, response.text
        return response.json()

    return post


def count_runs(world):
    client = MlflowClient(tracking_uri=world.settings.tracking_uri)
    return len(client.search_runs([e.experiment_id for e in client.search_experiments()]))


def expected_cka(world, first, second, indices, split="val", kernel="linear"):
    """Computed without the API. ``second`` is a key of ``world.adapters``, or None."""
    windows = world.windows(split, indices)
    values, valid = [], None
    for key in (first, second):
        encoder = world.encoder
        if key is not None:
            encoder = apply_adapter(encoder, world.adapters[key])
        layers = encoder.get_layer_activations(windows, default_layers(encoder))
        valid = valid_tokens(layers["output"]) if valid is None else valid
        values.append(select_tokens(layers, valid, 4096))
    return cka_matrix(*values, kernel)["matrix"].numpy()


def test_an_adapter_against_the_frozen_encoder(cka, world):
    found = cka(ONE, condition={"sample_indices": [5, 0, 9, 14]})
    assert (found["adapter_a"], found["adapter_b"]) == (f"{ONE}@2", None)
    assert (found["condition"], found["run_id"]) == (world.condition, None)
    matrix, names = np.array(found["matrix"]), found["layer_order"]
    assert names == list(default_layers(world.encoder)) == list(found["per_layer"])
    np.testing.assert_allclose(np.diag(matrix), list(found["per_layer"].values()))
    expected = expected_cka(world, (ONE, "2"), None, [0, 5, 9, 14])
    np.testing.assert_allclose(matrix, expected, atol=2e-3)
    assert matrix.min() >= 0 and 0.01 < 1 - np.diag(matrix).min() < 1


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("pair", [(ONE, ONE), (ZERO, None), (ZERO, ZERO)])
def test_the_matrix_of_equal_encoders_is_symmetric(cka, pair, kernel):
    """Also for an adapter that changes nothing against the frozen encoder."""
    matrix = np.array(cka(*pair, kernel=kernel)["matrix"])
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-4)
    np.testing.assert_allclose(np.diag(matrix), 1, atol=1e-4)
    off_diagonal = matrix[~np.eye(len(matrix), dtype=bool)]
    assert off_diagonal.min() < 0.9


def test_chosen_layers_and_kernel(cka, world):
    everything, chosen = cka(ONE, TWO), ["output", "block_0/mlp"]
    some = cka(ONE, TWO, layer_names=chosen)
    assert some["layer_order"] == chosen
    for name in chosen:
        assert some["per_layer"][name] == pytest.approx(everything["per_layer"][name], abs=1e-6)
    rbf = cka(ONE, TWO, kernel="rbf", condition={"sample_indices": [1, 2]})
    expected = expected_cka(world, (ONE, "2"), (TWO, "1"), [1, 2], kernel="rbf")
    np.testing.assert_allclose(rbf["matrix"], expected, atol=5e-3)


def test_windows_are_reproducible(cka):
    first, again = cka(condition={"seed": 3}), cka(condition={"seed": 3})
    assert first["matrix"] == again["matrix"]
    assert first["artifacts"] != again["artifacts"]
    assert cka(condition={"seed": 4})["matrix"] != first["matrix"]
    assert cka(condition={"split": "test", "batch_size": 2})["matrix"] != first["matrix"]


def test_a_moved_alias_never_gives_old_weights(client, cka, world):
    def promote(version):
        body = {"version": version, "alias": "latest"}
        response = client.post(f"/adapters/{ONE}/alias", json=body)
        assert response.status_code == 201

    by_version = {v: cka({"name": ONE, "version": v}) for v in ("1", "2")}
    assert by_version["1"]["matrix"] != by_version["2"]["matrix"]
    try:
        for version in ("1", "2", "1"):
            promote(version)
            found = cka(ONE)
            assert found["adapter_a"] == f"{ONE}@{version}"
            assert found["matrix"] == by_version[version]["matrix"]
    finally:
        promote("2")


def test_two_adapters_are_compared(client, world):
    runs = count_runs(world)
    body = {
        "adapter_a": {"name": ONE, "version": "1"},
        "adapter_b": {"name": TWO},
        "condition": {"name": world.condition, "batch_size": 16},
    }
    response = client.post("/probes/compare", json=body)
    assert response.status_code == 200, response.text
    found = response.json()
    metrics = found["metrics"]
    layers = list(default_layers(world.encoder))
    assert set(metrics) == {"cka", "procrustes", "procrustes_relative", "delta_similarity"}
    for name in ("cka", "procrustes", "procrustes_relative"):
        assert list(metrics[name]) == layers
    assert all(0 < value < 1 for value in metrics["cka"].values())
    assert all(value > 0 for value in metrics["procrustes"].values())
    changed = {"overall", *world.adapters[TWO, "1"].weights}
    assert set(metrics["delta_similarity"]) == changed
    assert all(abs(value) < 0.9 for value in metrics["delta_similarity"].values())

    lowest = min(metrics["cka"], key=metrics["cka"].get)
    pattern = (
        rf"Adapters {ONE}@1 and {TWO}@1 on condition {world.condition}: most similar at \S+ "
        rf"\(CKA=\d\.\d{{3}}\), most divergent at {lowest} \(CKA=\d\.\d{{3}}\)\. .*"
        r"Delta similarity ranges from -?\d\.\d{3} to -?\d\.\d{3}\."
    )
    assert re.fullmatch(pattern, found["summary"])

    assert set(found["artifacts"]) == {"cka_matrix.npy", "layer_order.json", "summary.json"}
    for name, url in found["artifacts"].items():
        file = client.get(url)
        assert file.status_code == 200
        kind = "x-npy" if name.endswith(".npy") else "json"
        assert file.headers["content-type"] == f"application/{kind}"
        assert name in file.headers["content-disposition"]
    matrix = np.load(io.BytesIO(client.get(found["artifacts"]["cka_matrix.npy"]).content))
    np.testing.assert_allclose(np.diag(matrix), list(metrics["cka"].values()), rtol=1e-6)
    assert count_runs(world) == runs  # nothing is logged


def test_linear_probes_of_two_adapters(client, world):
    def post(**condition):
        body = {
            "adapter_a": {"name": ONE},
            "adapter_b": {"name": ZERO},
            "include": ["linear_probe"],
        }
        body["condition"] = {"name": world.condition, **condition}
        response = client.post("/probes/compare", json=body)
        assert response.status_code == 200, response.text
        return response.json()

    found = post(batch_size=24)
    probe = found["metrics"]["linear_probe"]
    layers = default_layers(world.encoder)
    assert set(probe) == {"chance", *(f"{side}/{name}" for side in "ab" for name in layers)}
    assert all(0 <= value <= 1 for value in probe.values())
    assert "A linear probe reaches" in found["summary"]

    few = post(batch_size=2)
    assert few["metrics"] == {} and "The linear probe was skipped" in few["summary"]
    assert "linear_probes_skipped.json" in few["artifacts"]


def test_run_and_keep_in_mlflow(client, world):
    body = {
        "adapter": {"name": ONE},
        "condition": {"name": world.condition, "batch_size": 16},
        "probe_config": {"layer_ablation": {"enabled": True, "layer_indices": [0]}},
    }
    runs = count_runs(world)
    ephemeral = client.post("/probes/run", json=body)
    assert ephemeral.status_code == 200, ephemeral.text
    assert ephemeral.json()["run_id"] is None and count_runs(world) == runs

    response = client.post("/probes/run", json={**body, "log_to_mlflow": True})
    assert response.status_code == 200, response.text
    found, request_id = response.json(), response.headers["X-Request-ID"]
    run_id = found["run_id"]
    assert count_runs(world) == runs + 1
    metrics = found["metrics"]
    assert metrics == pytest.approx(ephemeral.json()["metrics"], abs=1e-5)
    kinds = {name.split("/")[0] for name in metrics}
    wanted = {"cka", "procrustes", "procrustes_relative", "jsd", "linear_probe", "weight_delta"}
    assert kinds == wanted | {"ablation"}
    for name in found["artifacts"]:
        assert client.get(found["artifacts"][name]).status_code == 200

    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "FINISHED" and run["tags"]["request_id"] == request_id
    assert (run["tags"]["adapter"], run["tags"]["condition"]) == (f"{ONE}@2", world.condition)
    assert run_id in [entry["run_id"] for entry in client.get(f"/adapters/{ONE}/runs").json()]

    probes = client.get(f"/runs/{run_id}/probes").json()
    assert probes["probe_metrics"] == {f"probe/{name}": v for name, v in metrics.items()}
    assert run["metrics"] == probes["probe_metrics"]
    for name, value in probes["probe_metrics"].items():
        assert probes["step_series"][name] == [[0, value]]

    files = client.get(f"/runs/{run_id}/artifacts").json()
    assert [file["path"] for file in files] == probes["artifact_paths"]
    assert {file["path"].rpartition("/")[2] for file in files} == set(found["artifacts"])
    types = {
        ".npy": "application/x-npy",
        ".npz": "application/x-npz",
        ".json": "application/json",
        ".pkl": "application/octet-stream",
    }
    for file in files:
        content = client.get(file["download_url"])
        assert content.status_code == 200 and len(content.content) == file["size_bytes"] > 0
        assert content.headers["content-type"] == file["content_type"]
        assert file["content_type"] == types["." + file["path"].rpartition(".")[2]]


def test_cka_is_kept_in_mlflow(client, cka, world):
    found = cka(ONE, TWO, log_to_mlflow=True)
    probes = client.get(f"/runs/{found['run_id']}/probes").json()
    expected = {
        f"probe/cka/{name.replace('/', '_')}": value for name, value in found["per_layer"].items()
    }
    assert probes["probe_metrics"] == expected
    assert probes["artifact_paths"] == ["probes/cka_matrix.npy", "probes/layer_order.json"]
    url = f"/runs/{found['run_id']}/artifacts/probes/cka_matrix.npy"
    np.testing.assert_allclose(np.load(io.BytesIO(client.get(url).content)), found["matrix"])
    tags = client.get(f"/runs/{found['run_id']}").json()["tags"]
    assert (tags["adapter"], tags["compared_with"]) == (f"{ONE}@2", f"{TWO}@1")


def test_files_of_runs(client, world):
    """The training run has files outside of ``probes/``, and here also a large one."""
    run_id = client.get(f"/adapters/{ONE}").json()["run_id"]
    assert client.get(f"/runs/{run_id}/artifacts").json() == []
    store = MlflowClient(tracking_uri=world.settings.tracking_uri)
    store.log_text(run_id, "x" * 1_000_001, "probes/large.txt")
    everything = client.get(f"/runs/{run_id}/artifacts", params={"scope": "all"}).json()
    paths = {file["path"] for file in everything}
    assert {"adapter/adapter.json", "adapter/weights.npz", "probes/large.txt"} <= paths
    large = client.get(f"/runs/{run_id}/artifacts/probes/large.txt")
    assert large.status_code == 413 and large.json()["code"] == "too_large"
    assert "MLflow directly" in large.json()["error"]
    for path in ("..%2F..%2Fmeta.yaml", "adapter/%2E%2E/%2E%2E/meta.yaml", "%2Fetc%2Fpasswd"):
        assert client.get(f"/runs/{run_id}/artifacts/{path}").status_code == 422
    assert client.get(f"/runs/{run_id}/artifacts/probes/nope.npy").status_code == 404
    for path in ("", "/probes", "/artifacts", "/artifacts/probes/x.npy"):
        assert client.get(f"/runs/{'0' * 32}{path}").status_code == 404
    for name in ("nope.npy", "..%2Fmeta.yaml"):
        assert client.get(f"/api/artifacts/{'0' * 32}/{name}").status_code == 404


def test_the_shared_encoder_is_never_changed(client, cka, world):
    cka(ONE)
    ablation = {"layer_ablation": {"enabled": True}, "linear_probe": {"enabled": False}}
    body = {"adapter": {"name": ONE}, "condition": {"name": world.condition}}
    assert client.post("/probes/run", json={**body, "probe_config": ablation}).status_code == 200
    state = client.app.state
    shared = state.encoder_cache.get("eeg")
    fresh = Encoder(state.encoder_cache.weights_file, "eeg")
    assert not lora_layers(shared)
    for mine, original in zip(shared.model.weights, fresh.model.weights, strict=True):
        np.testing.assert_array_equal(mine, original)
    # The cached adapted encoder is as it was before the ablation, too.
    adapted = state.adapter_cache.get("eeg", ONE, "2")
    assert adapted is not shared
    # Its frozen weights are not copies, but the same variables.
    variables = {id(variable._value) for variable in adapted.model.weights}
    assert {id(variable._value) for variable in shared.model.weights} < variables
    for path, layer in lora_layers(adapted).items():
        np.testing.assert_array_equal(layer.B, world.adapters[ONE, "2"].weights[path]["B"])
    assert {key[0] for key in state.adapter_cache.entries()} == {"eeg"}


def test_simultaneous_requests(cka):
    pairs = [(ONE, None), (TWO, None), (ONE, TWO), (ZERO, None)]
    alone = [cka(*pair)["matrix"] for pair in pairs]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(lambda pair: cka(*pair)["matrix"], pairs * 2))
    assert together == alone * 2


def test_not_enough_memory(client, cka, monkeypatch):
    def fail(*arguments):
        raise tf.errors.ResourceExhaustedError(None, None, "a shape of the batch")

    monkeypatch.setattr("lorascope.api.probing.layer_activations", fail)
    found = cka(status=503)
    assert found["code"] == "not_ready" and "smaller batch_size" in found["error"]
    monkeypatch.undo()
    cka()


def test_impossible_requests(client, cka, world):
    found = cka(condition={"name": "zzz"}, status=404)
    assert world.condition in found["details"]["valid_conditions"]
    assert cka("zzz", status=404)["code"] == "not_found"
    assert cka({"name": ONE, "version": "9"}, status=404)["code"] == "not_found"
    assert cka(condition={"sample_indices": [10**6]}, status=422)["code"] == "invalid_request"
    same = {"adapter_a": {"name": ONE}, "adapter_b": {"name": ONE, "version": "2"}}
    body = {**same, "condition": {"name": world.condition}}
    response = client.post("/probes/compare", json=body)
    assert response.status_code == 422 and "both adapters are" in response.json()["error"]


@pytest.mark.gpu
def test_recordings_of_another_modality(tmp_path):
    require_device("GPU")
    world = real_world(tmp_path)
    with TestClient(create_app(world.settings)) as client:
        body = {"adapter_a": {"name": ONE}, "condition": {"name": "fnirs_walking"}}
        response = client.post("/probes/cka", json=body)
    assert response.status_code == 422
    assert "is for eeg, but fnirs_walking has fnirs" in response.json()["error"]
