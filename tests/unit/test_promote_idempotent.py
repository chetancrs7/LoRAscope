"""Promotion: which SavedModel is written when, without MLflow and without an encoder."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from lorascope.api.errors import NotFoundError
from lorascope.serving import promote as module
from lorascope.serving.promote import promote, read_records

pytestmark = pytest.mark.unit


class Registry:
    """Aliases and adapters, as in ``AdapterRegistryClient``."""

    def __init__(self, **champions):
        self.champions = {name.replace("_", "-"): v for name, v in champions.items()}
        self.loaded = []
        self.closed = False

    def get_adapter(self, name, version=None, alias=None):
        if alias != "champion" or name not in self.champions:
            raise NotFoundError(f"adapter {name!r} has no alias {alias!r}", aliases=["newest"])
        return SimpleNamespace(
            name=name,
            version=self.champions[name],
            modality="eeg",
            encoder_sha="a" * 64,
            total_params=10,
        )

    def load_adapter(self, name, version):
        self.loaded.append((name, version))
        return f"weights of {name}@{version}"

    def set_alias(self, name, version, alias):
        assert alias == "champion"
        self.champions[name] = version

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def exports(monkeypatch):
    """The arguments of every export."""
    calls = []

    def write(weights_dir, adapter, modality, output_dir, registered):
        calls.append((adapter, modality, registered))
        folder = output_dir / str(len(calls))
        folder.mkdir(parents=True)
        return folder

    monkeypatch.setattr(module, "export_adapter_baked_savedmodel", write)
    return calls


@pytest.fixture
def places(tmp_path):
    return {"serving_dir": tmp_path / "champion", "records": tmp_path / "new/promotions.jsonl"}


def test_the_second_promotion_does_nothing(places, exports):
    registry = Registry(rest="3")
    first = promote(registry, "rest", **places)
    second = promote(registry, "rest", **places)
    assert first.is_new and not second.is_new
    assert first.record == second.record
    assert exports == [("weights of rest@3", "eeg", ("rest", "3"))]
    assert [path.name for path in places["serving_dir"].iterdir()] == ["1"]
    lines = places["records"].read_text().splitlines()
    assert len(lines) == 1

    record = json.loads(lines[0])
    age = datetime.now(UTC) - datetime.fromisoformat(record.pop("timestamp"))
    assert abs(age.total_seconds()) < 60
    assert record == {
        "adapter_name": "rest",
        "adapter_version": "3",
        "alias": "champion",
        "serving_model": "encoder_champion",
        "savedmodel_version": 1,
        "savedmodel_path": str(places["serving_dir"] / "1"),
        "encoder_sha": "a" * 64,
        "adapter_params": 10,
    }


def test_a_moved_alias_gives_a_new_version(places):
    registry = Registry(rest="1")
    promote(registry, "rest", **places)
    registry.champions["rest"] = "2"
    assert promote(registry, "rest", **places).record["savedmodel_version"] == 2


def test_an_earlier_adapter_can_come_back(places):
    """It has a record already, but it is not the one that is served."""
    registry = Registry(rest="1", oddball="1")
    for name in ("rest", "oddball", "rest"):
        assert promote(registry, name, **places).is_new
    assert not promote(registry, "rest", **places).is_new
    assert [r["adapter_name"] for r in read_records(places["records"])] == [
        "rest",
        "oddball",
        "rest",
    ]


def test_a_deleted_savedmodel_is_written_again(places):
    registry = Registry(rest="1")
    promote(registry, "rest", **places)
    (places["serving_dir"] / "1").rmdir()
    assert promote(registry, "rest", **places).is_new


def test_another_serving_model_is_independent(places, tmp_path):
    registry = Registry(rest="1")
    promote(registry, "rest", **places)
    other = {**places, "serving_dir": tmp_path / "other", "serving_model": "other"}
    assert promote(registry, "rest", **other).is_new
    assert not promote(registry, "rest", **places).is_new


def test_a_failed_export_leaves_no_record(places, monkeypatch):
    def fail(*arguments, **values):
        raise ValueError("the adapter does not fit")

    monkeypatch.setattr(module, "export_adapter_baked_savedmodel", fail)
    with pytest.raises(ValueError, match="does not fit"):
        promote(Registry(rest="1"), "rest", **places)
    assert not places["records"].exists()


def test_command(places, monkeypatch, capsys):
    registry, addresses = Registry(rest="1"), []
    monkeypatch.setattr(
        module, "AdapterRegistryClient", lambda address: addresses.append(address) or registry
    )
    command = ["--adapter", "rest", "--serving-dir", str(places["serving_dir"])]
    command += ["--records", str(places["records"]), "--tracking-uri", "http://mlflow"]
    assert module.main(command) == 0
    expected = "Promoted rest@1 (alias champion) to encoder_champion version 1.\n"
    assert capsys.readouterr().out == expected
    assert module.main(command) == 0
    assert "already promoted" in capsys.readouterr().out
    assert module.main([*command, "--version", "2"]) == 0
    assert "Promoted rest@2" in capsys.readouterr().out
    assert registry.champions == {"rest": "2"}
    assert registry.closed and set(addresses) == {"http://mlflow"}


def test_a_missing_alias_is_explained(places, monkeypatch, capsys):
    monkeypatch.setattr(module, "AdapterRegistryClient", lambda address: Registry())
    assert module.main(["--adapter", "rest", "--records", str(places["records"])]) == 1
    found = capsys.readouterr()
    assert "has no alias 'champion'" in found.err and "newest" in found.err and not found.out
