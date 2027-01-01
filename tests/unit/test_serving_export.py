"""SavedModels for TensorFlow Serving, made from small encoders with random weights."""

import json

import numpy as np
import pytest
import tensorflow as tf

from lorascope.api.cache import WEIGHTS_FILE
from lorascope.encoder import Encoder
from lorascope.lora import LoRAConfig, apply_adapter
from lorascope.serving import export
from lorascope.serving.export import (
    export_adapter_baked_savedmodel,
    export_encoder_savedmodel,
    list_versions,
    read_metadata,
    verify_savedmodel_roundtrip,
)
from tests.api_tools import make_adapter
from tests.small_encoder import DIM, INPUTS, make_inputs, write_checkpoint, write_refs

pytestmark = pytest.mark.unit

PROVENANCE = export.Provenance("a" * 64, "0" * 40)


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Like ``~/refs/weights``, by modality."""
    folders = {}
    for modality in INPUTS:
        folders[modality] = tmp_path_factory.mktemp(modality)
        file = folders[modality] / WEIGHTS_FILE
        file.parent.mkdir()
        write_checkpoint(file, modality)
        write_refs(folders[modality])
    return folders


@pytest.fixture(scope="module")
def encoders(weights):
    return {
        modality: Encoder(folder / WEIGHTS_FILE, modality) for modality, folder in weights.items()
    }


def serving_inputs(encoder, inputs):
    """What a client of TensorFlow Serving sends for the inputs of ``Encoder``."""
    prepared = {name: tensor.numpy() for name, tensor in encoder.prepare(inputs).items()}
    given = {"inputs": prepared["x"]}
    if "channel_positions" in prepared:
        given["channel_positions"] = prepared["channel_positions"]
    return given


@pytest.mark.parametrize("modality", list(INPUTS))
def test_the_output_survives_the_export(modality, encoders, tmp_path):
    encoder, inputs = encoders[modality], make_inputs(modality)
    folder = export_encoder_savedmodel(encoder, tmp_path, provenance=PROVENANCE)
    assert folder == tmp_path / "1"
    # This loads it like TensorFlow Serving. tf.saved_model.load would also accept a model whose
    # variables are restored in the wrong place.
    found = verify_savedmodel_roundtrip(folder, serving_inputs(encoder, inputs))
    assert list(found) == ["outputs"]
    expected = encoder(inputs).numpy()
    assert np.abs(expected).max() > 0.1
    np.testing.assert_allclose(found["outputs"], expected, rtol=0, atol=1e-6)


def test_fmri_needs_the_signal_only(encoders, tmp_path):
    folder = export_encoder_savedmodel(encoders["fmri"], tmp_path, provenance=PROVENANCE)
    x = make_inputs("fmri")["x"]
    found = verify_savedmodel_roundtrip(folder, x)["outputs"]
    np.testing.assert_allclose(found, encoders["fmri"](x), rtol=0, atol=1e-6)


def test_every_variable_is_stored_once(encoders, tmp_path):
    folder = export_encoder_savedmodel(encoders["eeg"], tmp_path, provenance=PROVENANCE)
    with tf.Graph().as_default() as graph, tf.compat.v1.Session(graph=graph) as session:
        tf.compat.v1.saved_model.load(session, ["serve"], str(folder))
        variables = [node for node in graph.as_graph_def().node if node.op == "VarHandleOp"]
    assert len(variables) == len(encoders["eeg"].model.weights)


def test_an_adapter_is_baked_in(weights, encoders, tmp_path):
    config = LoRAConfig(rank=2, alpha=4, dropout=0, target_modules=("wq", "wv", "patch_projection"))
    adapter = make_adapter("mine", encoders["eeg"], config, 0, weights["eeg"])
    folder = export_adapter_baked_savedmodel(
        weights["eeg"], adapter, "eeg", tmp_path, registered=("lorascope-rest", "3")
    )
    inputs = make_inputs("eeg")
    found = verify_savedmodel_roundtrip(folder, serving_inputs(encoders["eeg"], inputs))["outputs"]
    adapted = apply_adapter(encoders["eeg"], adapter)(inputs)
    np.testing.assert_allclose(found, adapted, rtol=0, atol=1e-6)
    assert np.abs(found - encoders["eeg"](inputs)).max() > 1e-2
    metadata = read_metadata(folder)
    assert metadata["adapter"] == {"name": "lorascope-rest", "version": "3"}
    assert metadata["encoder_sha"] == adapter.encoder_sha

    with pytest.raises(ValueError, match="was made for"):
        export_adapter_baked_savedmodel(weights["fnirs"], adapter, "fnirs", tmp_path)
    unregistered = export_adapter_baked_savedmodel(weights["eeg"], adapter, "eeg", tmp_path)
    assert unregistered.name == "2"
    assert read_metadata(unregistered)["adapter"] == {"name": "mine", "version": None}


def test_metadata(encoders, tmp_path):
    folder = export_encoder_savedmodel(encoders["fnirs"], tmp_path, provenance=PROVENANCE)
    metadata = json.loads((folder / "metadata.json").read_text())
    assert metadata.pop("created_at").endswith("+00:00")
    assert metadata == {
        "modality": "fnirs",
        "encoder_name": "test",
        "encoder_sha": "a" * 64,
        "encoder_repo_sha": "0" * 40,
        "adapter": None,
        "signature_key": "serving_default",
        "input_spec": {
            "inputs": {"shape": [None, None, None], "dtype": "float32"},
            "channel_positions": {"shape": [None, None, 6], "dtype": "float32"},
        },
        "output_spec": {"outputs": {"shape": [None, None, DIM], "dtype": "float32"}},
        "sample_rate": 5.0,
        "samples_per_token": 10,
    }


def test_versions(encoders, tmp_path, monkeypatch):
    """Every export gets the next number, and one that fails leaves nothing behind."""
    monkeypatch.setattr(
        export.tf.saved_model, "save", lambda module, path, signatures: tf.io.gfile.makedirs(path)
    )

    def write(**values):
        folder = export_encoder_savedmodel(
            encoders["eeg"], tmp_path / "model", provenance=PROVENANCE, **values
        )
        return folder.name

    assert list_versions(tmp_path / "model") == []
    assert write() == "1"
    (tmp_path / "model/.tmp-123").mkdir()
    (tmp_path / "model/notes").mkdir()
    (tmp_path / "model/12").write_text("a file")
    assert write(version=9) == "9" and write() == "10"
    assert list_versions(tmp_path / "model") == [1, 9, 10]
    with pytest.raises(FileExistsError, match="already exists"):
        write(version=9)

    def fail(module, path, signatures):
        tf.io.gfile.makedirs(path)
        raise OSError("the disk is full")

    before = sorted((tmp_path / "model").iterdir())
    monkeypatch.setattr(export.tf.saved_model, "save", fail)
    with pytest.raises(OSError, match="full"):
        write()
    assert sorted((tmp_path / "model").iterdir()) == before


def test_a_loaded_encoder_cannot_be_exported(encoders, tmp_path):
    encoders["eeg"].save(tmp_path / "saved")
    loaded = Encoder.from_savedmodel(tmp_path / "saved", "eeg")
    with pytest.raises(ValueError, match="cannot be exported"):
        export_encoder_savedmodel(loaded, tmp_path / "model", provenance=PROVENANCE)


def test_command(weights, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(export, "read_provenance", lambda encoder: PROVENANCE)
    command = ["--serving-dir", str(tmp_path), "--weights-dir", str(weights["eeg"])]
    export.main(command)
    created = (tmp_path / "1/metadata.json").read_text()
    export.main(command)
    assert "already exists" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        export.main([*command, "--modality", "fmri"])
    assert "holds the encoder for eeg" in capsys.readouterr().err
    assert (tmp_path / "1/metadata.json").read_text() == created
