"""The registry client, with MLflow replaced by a mock."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos import databricks_pb2
from requests.exceptions import ConnectionError as NoConnection

from lorascope.api.errors import (
    ConflictError,
    InvalidRequestError,
    NotFoundError,
    NotReadyError,
    TooLargeError,
    UpstreamError,
)
from lorascope.api.registry import AdapterRegistryClient, content_type, mlflow_errors

pytestmark = pytest.mark.unit

ADAPTER = {
    "name": "rest-r2",
    "config": {"rank": 2, "alpha": 4.0},
    "modality": "eeg",
    "encoder_sha": "a" * 64,
    "encoder_repo_sha": "b" * 40,
    "training_metadata": {"config_hash": "c"},
    "modules": {"block_0/attention/wq": {"A": [16, 2], "B": [2, 16]}},
}
RUN = "f" * 32


class Page(list):
    token = None


def missing(message="not found"):
    return MlflowException(message, databricks_pb2.RESOURCE_DOES_NOT_EXIST)


def version(number, name="one"):
    return SimpleNamespace(
        name=name, version=number, run_id=RUN, creation_timestamp=1_000, tags={"adapter_name": "x"}
    )


@pytest.fixture
def client(tmp_path):
    """One adapter with the versions 1 and 2. The alias ``newest`` points to version 1."""
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter/adapter.json").write_text(json.dumps(ADAPTER))
    aliases = {"newest": 1, "best": 2}

    def by_alias(name, alias):
        if alias not in aliases:
            raise MlflowException(f"alias {alias}", databricks_pb2.INVALID_PARAMETER_VALUE)
        return version(aliases[alias])

    def model(name):
        if name != "one":
            raise missing()
        return SimpleNamespace(name="one", aliases=dict(aliases))

    def get_version(name, number):
        if name != "one" or int(number) not in (1, 2):
            raise missing()
        return version(int(number))

    mock = MagicMock()
    mock.search_registered_models.return_value = Page([SimpleNamespace(name="one")])
    mock.search_model_versions.return_value = Page([version(1), version(2)])
    mock.get_registered_model.side_effect = model
    mock.get_model_version.side_effect = get_version
    mock.get_model_version_by_alias.side_effect = by_alias
    mock.get_model_version_download_uri.return_value = f"file://{tmp_path / 'adapter'}"
    mock.set_registered_model_alias.side_effect = lambda name, alias, number: aliases.update(
        {alias: int(number)}
    )
    mock.aliases = aliases
    return mock


@pytest.fixture
def registry(client, tmp_path):
    return make_registry(client, tmp_path)


def make_registry(client, tmp_path, **settings):
    registry = AdapterRegistryClient(f"file:{tmp_path / 'x'}", download_dir=tmp_path, **settings)
    registry.client = client
    return registry


def test_get_an_adapter_by_version(registry, client):
    found = registry.get_adapter("one", version="2")
    assert (found.name, found.version, found.aliases, found.run_id) == ("one", "2", ["best"], RUN)
    assert (found.modality, found.rank, found.alpha, found.config_hash) == ("eeg", 2, 4, "c")
    assert (found.total_params, found.byte_size) == (64, 256)
    assert found.registered_at.timestamp() == 1
    client.get_model_version_by_alias.assert_not_called()


def test_get_an_adapter_by_alias(registry, client):
    assert registry.get_adapter("one", alias="best").version == "2"
    client.get_model_version_by_alias.assert_called_once_with("one", "best")


@pytest.mark.parametrize("arguments", [{}, {"alias": "latest"}, {"alias": "Latest"}])
def test_latest_is_the_default_and_stands_for_newest(registry, client, arguments):
    found = registry.get_adapter("one", **arguments)
    assert (found.version, found.aliases) == ("1", ["newest"])
    client.get_model_version_by_alias.assert_called_once_with("one", "newest")


def test_what_does_not_exist(registry):
    for arguments in ({}, {"version": "1"}, {"alias": "best"}):
        with pytest.raises(NotFoundError, match="zzz"):
            registry.get_adapter("zzz", **arguments)
    with pytest.raises(NotFoundError, match="no version 9"):
        registry.get_adapter("one", version="9")
    with pytest.raises(NotFoundError, match="no alias 'x'") as caught:
        registry.get_adapter("one", alias="x")
    assert caught.value.details == {"aliases": ["best", "newest"]}


def test_list_adapters(registry, client):
    assert [(a.name, a.version) for a in registry.list_adapters()] == [("one", "1")]


def test_without_the_alias_latest_the_highest_version_is_listed(registry, client):
    del client.aliases["newest"]
    assert [(a.name, a.version) for a in registry.list_adapters()] == [("one", "2")]
    with pytest.raises(NotFoundError, match="no alias 'latest'"):
        registry.get_adapter("one")


def test_models_that_are_not_adapters_are_not_listed(registry, tmp_path):
    (tmp_path / "adapter/adapter.json").unlink()
    assert registry.list_adapters() == []
    with pytest.raises(NotFoundError, match="not a LoRAscope adapter"):
        registry.get_adapter("one")


def test_lists_have_all_pages(registry, client):
    first, second = Page([version(1)]), Page([version(2)])
    first.token = "more"
    client.search_model_versions.side_effect = lambda filter_string, page_token: (
        second if page_token == "more" else first
    )
    assert [a.version for a in registry.list_versions("one")] == ["2", "1"]


def test_versions_of_nothing(registry, client):
    client.search_model_versions.return_value = Page()
    with pytest.raises(NotFoundError):
        registry.list_versions("zzz")


def test_set_alias(registry, client):
    assert registry.get_adapter("one").version == "1"
    changed = registry.set_alias("one", "2", "latest")
    client.set_registered_model_alias.assert_called_once_with("one", "newest", "2")
    assert (changed.version, changed.aliases) == ("2", ["best", "newest"])
    assert registry.get_adapter("one").version == "2"  # at once
    registry.set_alias("one", "1", "production")
    assert registry.get_adapter("one", alias="production").version == "1"


def test_an_alias_needs_an_existing_version(registry, client):
    with pytest.raises(NotFoundError):
        registry.set_alias("one", "9", "latest")
    client.set_registered_model_alias.assert_not_called()


def test_metadata_is_kept_for_a_while(client, tmp_path):
    registry = make_registry(client, tmp_path)
    for _ in range(3):
        registry.get_adapter("one")
    assert client.get_model_version_by_alias.call_count == 1
    client.aliases["newest"] = 2  # by somebody else
    assert registry.get_adapter("one").version == "1"

    registry = make_registry(client, tmp_path, ttl_s=0)
    assert registry.get_adapter("one").version == "2"
    client.aliases["newest"] = 1
    assert registry.get_adapter("one").version == "1"


def test_local_files_are_used_where_they_are(registry, tmp_path):
    assert registry.get_adapter_dir("one", "1") == tmp_path / "adapter"


def test_remote_files_are_downloaded_once(client, tmp_path, monkeypatch):
    client.get_model_version_download_uri.return_value = "mlflow-artifacts:/1/adapter"
    downloads = []

    def download(artifact_uri, dst_path, tracking_uri):
        downloads.append(artifact_uri)
        folder = tmp_path / dst_path / "adapter"
        folder.mkdir()
        (folder / "adapter.json").write_text(json.dumps(ADAPTER))
        return str(folder)

    monkeypatch.setattr("mlflow.artifacts.download_artifacts", download)
    for _ in range(2):  # the second client finds the files of the first one
        registry = make_registry(client, tmp_path)
        folder = registry.get_adapter_dir("one", "1")
        assert folder == registry.get_adapter_dir("one", "1")
        assert folder.parent == tmp_path and (folder / "adapter.json").is_file()
    assert downloads == ["mlflow-artifacts:/1/adapter"]
    assert {path.name for path in tmp_path.iterdir()} == {"adapter", folder.name}


def test_lost_files(registry, client):
    client.get_model_version_download_uri.return_value = "file:///does/not/exist"
    with pytest.raises(UpstreamError, match="lost the files"):
        registry.get_adapter("one")
    assert registry.list_adapters() == []


def unreachable(**arguments):
    try:
        raise NoConnection("http://secret:5000")
    except NoConnection:
        raise MlflowException("failed: http://secret:5000") from None


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (missing(), NotFoundError),
        (MlflowException("x", databricks_pb2.RESOURCE_ALREADY_EXISTS), ConflictError),
        (MlflowException("x", databricks_pb2.INVALID_PARAMETER_VALUE), InvalidRequestError),
        (MlflowException("secret", databricks_pb2.TEMPORARILY_UNAVAILABLE), NotReadyError),
        (MlflowException("secret"), UpstreamError),
        (NoConnection("secret"), NotReadyError),
    ],
)
def test_errors_of_mlflow_are_translated(error, expected):
    with pytest.raises(expected) as caught, mlflow_errors():
        raise error
    assert type(caught.value) is expected
    assert "secret" not in caught.value.message


def test_a_server_that_is_down_is_not_ready(registry, client):
    client.search_experiments.side_effect = unreachable
    with pytest.raises(NotReadyError) as caught:
        registry.check()
    assert "secret" not in caught.value.message


def test_a_run_shows_only_its_results(registry, client):
    metrics = {
        "probe/cka/output": 0.5,
        "final_loss": 1.0,
        "train_loss": 2.0,
        "probe/x": float("nan"),
    }
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(
            run_id=RUN, experiment_id="1", run_name="n", status="FINISHED", start_time=0, end_time=0
        ),
        data=SimpleNamespace(metrics=metrics, tags={"mlflow.user": "secret", "condition": "rest"}),
    )
    run = registry.get_run(RUN)
    assert run.metrics == {"probe/cka/output": 0.5, "final_loss": 1.0}
    assert run.tags == {"condition": "rest"}


def file(path, size=10, is_dir=False):
    return SimpleNamespace(path=path, file_size=size, is_dir=is_dir)


@pytest.fixture
def files(client, tmp_path):
    folders = {
        None: [file("probes", None, True), file("config.yaml")],
        "probes": [file("probes/step_1", None, True), file("probes/big.npy", 50_000_001)],
        "probes/step_1": [file("probes/step_1/a b.json")],
    }

    def download(run_id, path, folder):
        target = tmp_path / folder / "file"
        target.write_bytes(path.encode())
        return str(target)

    client.list_artifacts.side_effect = lambda run_id, folder: folders.get(folder, [])
    client.download_artifacts.side_effect = download


def test_list_artifacts(registry, files):
    found = registry.list_artifacts(RUN)
    assert [(f.path, f.size_bytes) for f in found] == [
        ("probes/step_1/a b.json", 10),
        ("probes/big.npy", 50_000_001),
    ]
    assert found[0].download_url == f"/runs/{RUN}/artifacts/probes/step_1/a%20b.json"
    everything = registry.list_artifacts(RUN, probes_only=False)
    assert [f.path for f in everything][-1] == "config.yaml" and len(everything) == 3


def test_an_artifact_is_downloaded_once(registry, client, files):
    for _ in range(2):
        assert registry.read_artifact(RUN, "config.yaml") == b"config.yaml"
    assert client.download_artifacts.call_count == 1
    folder = registry._files.get((RUN, "config.yaml", 10), lambda: None).parent
    assert folder.is_dir()
    registry.close()
    assert not folder.exists()


def test_large_artifacts_are_refused(registry, client, files):
    with pytest.raises(TooLargeError, match="MLflow directly") as caught:
        registry.read_artifact(RUN, "probes/big.npy")
    assert caught.value.details["size_bytes"] == 50_000_001
    client.download_artifacts.assert_not_called()


@pytest.mark.parametrize(
    "path", ["../meta.yaml", "probes/../../x", "/etc/passwd", "", "a//b", "./a", "..\\x", "a/"]
)
def test_paths_cannot_leave_the_run(registry, client, files, path):
    with pytest.raises(InvalidRequestError):
        registry.read_artifact(RUN, path)
    client.list_artifacts.assert_not_called()


@pytest.mark.parametrize("path", ["nope.json", "probes", "probes/nope/x.npy"])
def test_missing_artifacts(registry, files, path):
    with pytest.raises(NotFoundError):
        registry.read_artifact(RUN, path)


def test_content_types():
    expected = {
        "a/cka_matrix.npy": "application/x-npy",
        "x.npz": "application/x-npz",
        "x.json": "application/json",
        "x.PNG": "image/png",
        "x.pkl": "application/octet-stream",
        "config.yaml": "application/yaml",
        "MLmodel": "application/octet-stream",
    }
    assert {path: content_type(path) for path in expected} == expected
