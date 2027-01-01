"""The import of ``./mlruns`` into the database of the stack's MLflow server."""

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest
from mlflow import MlflowClient

from lorascope.encoder import Encoder
from lorascope.lora import LoRAConfig
from tests.api_tools import ONE, TWO, register_all
from tests.data_tools import ROOT
from tests.small_encoder import write_checkpoint, write_refs

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def script():
    """The script belongs to the image and not to the package."""
    spec = importlib.util.spec_from_file_location(
        "import_store", ROOT / "deploy/mlflow/import_store.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    folder = tmp_path_factory.mktemp("store")
    write_refs(folder)
    encoder = Encoder(write_checkpoint(folder / "encoder.npz", "eeg"), "eeg")
    config = LoRAConfig(rank=2, alpha=4, dropout=0, target_modules=("wq", "patch_projection"))
    register_all(folder, encoder, config, folder, 0.3)
    return folder / "mlruns"


def snapshot(folder: Path) -> dict[str, tuple[int, bytes]]:
    files = (path for path in folder.rglob("*") if path.is_file())
    return {str(path): (path.stat().st_mtime_ns, path.read_bytes()) for path in files}


def test_import(script, store, tmp_path, capsys):
    before = snapshot(store)
    target = tmp_path / "server"
    target.mkdir()
    for name in (".mlflow.db", ".mlflow.db-wal", ".mlflow.db-shm"):
        (target / name).write_text("left over from an import that was interrupted")
    assert script.import_store(store, target)
    assert snapshot(store) == before
    # Nothing is left in a second file, which the rename would have lost.
    assert sorted(path.name for path in target.iterdir()) == ["artifacts", "mlflow.db"]

    client = MlflowClient(f"sqlite:///{target / 'mlflow.db'}")
    names = {model.name: dict(model.aliases) for model in client.search_registered_models()}
    assert names[ONE] == {"newest": 2} and names[TWO] == {"newest": 1}
    version = client.get_model_version_by_alias(ONE, "newest")
    run = client.get_run(version.run_id)
    assert run.data.metrics["final_loss"] == 0.5 and run.data.tags["adapter_name"] == "one-b"

    # The server answers for mlflow-artifacts:/, which it looks up in target/artifacts.
    address = client.get_model_version_download_uri(ONE, version.version)
    assert address.startswith("mlflow-artifacts:/") and run.info.artifact_uri in address
    folder = target / "artifacts" / address.removeprefix("mlflow-artifacts:/")
    assert json.loads((folder / "adapter.json").read_text())["name"] == "one-b"

    # A second start keeps what the server has recorded since.
    client.set_registered_model_alias(ONE, "champion", "1")
    assert not script.import_store(store, target)
    assert str(client.get_model_version_by_alias(ONE, "champion").version) == "1"


def test_nothing_to_import(script, tmp_path):
    (tmp_path / "empty").mkdir()
    assert not script.import_store(tmp_path / "empty", tmp_path / "server")
    assert not (tmp_path / "server/mlflow.db").exists()


def test_foreign_addresses_stop_the_import(script, store, tmp_path):
    """They would only fail later, when somebody asks for the file."""
    script.import_store(store, tmp_path)
    connection = sqlite3.connect(tmp_path / "mlflow.db")
    with connection:
        connection.execute("UPDATE runs SET artifact_uri = 'file:///elsewhere/1/artifacts'")
    connection.close()
    with pytest.raises(ValueError, match=r"runs.artifact_uri has addresses outside of the store"):
        script.rewrite_addresses(tmp_path / "mlflow.db")
