"""An MLflow model format ("flavour") for LoRA adapters.

An adapter is not a Keras model, so none of MLflow's own flavours fits. This one is a folder
with the two files of ``LoRAAdapter.save`` and two small text files:

- ``MLmodel`` tells MLflow which code loads the folder.
- ``flavour_config.json`` names the encoder that the adapter belongs to.

The encoder is not part of the folder. This module needs only MLflow and ``lorascope.lora``,
none of the training code.
"""

import json
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.pyfunc
from mlflow.models import Model

from lorascope.lora.adapter import LoRAAdapter

FLAVOUR = "lorascope.lora"
CONFIG_FILE = "flavour_config.json"


class LoRAscopeAdapterFlavour(mlflow.pyfunc.PythonModel):  # type: ignore[name-defined]
    """What ``mlflow.pyfunc.load_model`` returns for an adapter, inside its own wrapper.

    ``adapter`` is the adapter itself. Phases 8 and 9 will apply it to an encoder that they
    have loaded: which weights fit is said by ``encoder_weights_sha`` and ``encoder_modality``.
    """

    # MLflow's own switch for its advice to declare the input. An adapter alone has none.
    _skip_type_hint_validation = True

    def __init__(self, adapter_dir: str, encoder_weights_sha: str, encoder_modality: str) -> None:
        self.adapter_dir = adapter_dir
        self.encoder_weights_sha = encoder_weights_sha
        self.encoder_modality = encoder_modality
        self.adapter = LoRAAdapter.load(adapter_dir)
        found = (self.adapter.encoder_sha, self.adapter.modality)
        if found != (encoder_weights_sha, encoder_modality):
            raise ValueError(f"{CONFIG_FILE} in {adapter_dir} describes another encoder")

    def get_raw_model(self) -> LoRAAdapter:
        """What ``mlflow.pyfunc.load_model(...).get_raw_model()`` returns."""
        return self.adapter

    # MLflow reads type hints here as the format of the input, so there are none.
    def predict(self, context, model_input=None, params=None):  # type: ignore[no-untyped-def]
        """Not available: the folder does not hold the encoder that would be needed."""
        raise NotImplementedError(
            "an adapter cannot predict on its own: load it with "
            "lorascope.training.mlflow_flavour.load_model and use lorascope.lora.apply_adapter"
        )


def save_model(adapter: LoRAAdapter, path: str | Path) -> None:
    """Write ``adapter`` to the folder ``path`` as an MLflow model."""
    folder = Path(path)
    adapter.save(folder)
    settings = {"encoder_weights_sha": adapter.encoder_sha, "encoder_modality": adapter.modality}
    (folder / CONFIG_FILE).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    model = Model()
    model.add_flavor(FLAVOUR, config=CONFIG_FILE, lorascope_version=version("lorascope"))
    mlflow.pyfunc.add_to_model(model, loader_module=__name__)
    model.save(str(folder / "MLmodel"))


def load_model(model_uri: str | Path) -> LoRAAdapter:
    """Load an adapter from a folder or from any MLflow address.

    For example ``models:/lorascope-eeg_rest_pd@newest`` or ``runs:/<run id>/adapter``.
    """
    is_folder = Path(model_uri).is_dir()
    folder = model_uri if is_folder else mlflow.artifacts.download_artifacts(str(model_uri))
    if FLAVOUR not in Model.load(str(Path(folder) / "MLmodel")).flavors:
        raise ValueError(f"{model_uri} is not a LoRAscope adapter")
    return _load_pyfunc(str(folder)).adapter


def _load_pyfunc(path: str) -> LoRAscopeAdapterFlavour:
    """MLflow calls this, because ``MLmodel`` names this module as the loader."""
    settings = json.loads((Path(path) / CONFIG_FILE).read_text(encoding="utf-8"))
    return LoRAscopeAdapterFlavour(path, **settings)
