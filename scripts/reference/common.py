"""Shared helpers for the scripts that run the PyTorch reference.

These scripts run in the ``ref-torch`` environment only. They read the pinned
``~/refs/universal-brain`` checkout and never write to it.
"""

import json
import os
from pathlib import Path

REFS = Path.home() / "refs"
WEIGHTS = REFS / "weights" / "universal-brain-xtiny"
WEIGHTS_NPZ = REFS / "weights" / "universal-brain-xtiny-npz" / "encoder.npz"
ONNX_DIR = REFS / "onnx"
REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"

MODEL_NAME = "facebook/universal-brain-xtiny"
MODALITIES = ("eeg", "meg", "ieeg", "fnirs", "fmri")

# The iEEG and fMRI input layers need brain-atlas files that the reference library
# downloads on first use. Keep them, and the caches of the libraries involved, in ~/refs.
_ATLASES = REFS / "atlases"
os.environ.setdefault("TORCH_HOME", str(_ATLASES / "torch"))
os.environ.setdefault("MNE_DATA", str(_ATLASES / "mne"))
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(_ATLASES / "mne-home"))
os.environ.setdefault("LOGURU_LEVEL", "ERROR")  # deprecation notices of a dependency
for _name in ("MNE_DATA", "_MNE_FAKE_HOME_DIR"):
    Path(os.environ[_name]).mkdir(parents=True, exist_ok=True)


def reference_commit() -> str:
    """The pinned commit of the reference repository."""
    return (REFS / "universal-brain.pin").read_text().split()[0]


def model_revision() -> str:
    """The Hugging Face revision that the local checkpoint was downloaded from."""
    metadata = WEIGHTS / ".cache" / "huggingface" / "download" / "model.safetensors.metadata"
    return metadata.read_text().split()[0]


def release_config() -> dict:
    """The checkpoint's own ``config.json``."""
    return json.loads((WEIGHTS / "config.json").read_text())


def load_reference(modality: str):
    """The PyTorch encoder of one modality, on the CPU, in evaluation mode."""
    from universal_brain import load_encoder

    return load_encoder(WEIGHTS, device=modality, progress=False).eval()


def use_float32_attention(encoder) -> None:
    """Make the encoder run its attention in float32 on CUDA too.

    By default the reference runs attention in bfloat16 on Ampere or newer GPUs, which
    changes the outputs by about 0.02. Its own fallback is float32 scaled dot-product
    attention, the same path that it uses on the CPU.
    """
    for block in encoder.model.encoder.layers.values():
        block.attention.varlen = False
