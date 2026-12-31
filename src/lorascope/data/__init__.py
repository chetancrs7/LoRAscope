"""From OpenNeuro datasets to the tensors that the encoder reads. See docs/data.md."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lorascope.data.config import ConditionConfig, load_condition
    from lorascope.data.loader import list_bids_files, openneuro_download
    from lorascope.data.manifest import (
        ConditionManifest,
        CorpusManifest,
        build_manifest,
        load_manifest,
        validate_files,
    )
    from lorascope.data.preprocess import preprocess_condition, preprocess_recording
    from lorascope.data.split import make_splits
    from lorascope.data.tensorize import WindowSet, cut_windows, tensorize_condition

__all__ = [
    "ConditionConfig",
    "ConditionManifest",
    "CorpusManifest",
    "WindowSet",
    "build_manifest",
    "cut_windows",
    "list_bids_files",
    "load_condition",
    "load_manifest",
    "make_splits",
    "openneuro_download",
    "preprocess_condition",
    "preprocess_recording",
    "tensorize_condition",
    "validate_files",
]

_MODULES = {
    "config": ("ConditionConfig", "load_condition"),
    "loader": ("list_bids_files", "openneuro_download"),
    "manifest": (
        "ConditionManifest",
        "CorpusManifest",
        "build_manifest",
        "load_manifest",
        "validate_files",
    ),
    "preprocess": ("preprocess_condition", "preprocess_recording"),
    "split": ("make_splits",),
    "tensorize": ("WindowSet", "cut_windows", "tensorize_condition"),
}


def __getattr__(name: str) -> Any:
    """Import a public name when it is first used.

    ``python -m lorascope.data.<stage>`` warns if this package has already imported that
    module. It also saves loading MNE to read a manifest.
    """
    for module, names in _MODULES.items():
        if name in names:
            return getattr(importlib.import_module(f"{__name__}.{module}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
