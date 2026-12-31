"""Named LoRA adapters: saving them, attaching them to an encoder, and comparing them.

An adapter is a folder with two files. ``adapter.json`` describes it, and ``weights.npz``
holds the arrays ``<module path>/A`` and ``<module path>/B``.
"""

import datetime
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, NamedTuple, Self

import numpy as np
import numpy.typing as npt
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from lorascope.encoder import Encoder
from lorascope.lora.config import LoRAConfig
from lorascope.lora.inject import inject_lora, lora_layers

METADATA_FILE, WEIGHTS_FILE = "adapter.json", "weights.npz"
#: Where Phase 1 recorded which weights and which reference code are in use.
REFS = Path.home() / "refs"

Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class Provenance(NamedTuple):
    """Which weights and which reference code an adapter belongs to."""

    encoder_sha: str
    encoder_repo_sha: str


def read_provenance(encoder: Encoder, refs: str | Path = REFS) -> Provenance:
    """Read the hashes in ``weights.meta.txt`` and ``universal-brain.pin``.

    ``ValueError`` if these files describe other weights or other code than ``encoder``
    was made from.
    """
    lines = Path(refs, "weights.meta.txt").read_text(encoding="utf-8").splitlines()
    values = dict(line.split(": ", 1) for line in lines if ": " in line)
    commit = Path(refs, "universal-brain.pin").read_text(encoding="utf-8").strip()
    found = (values["hf_revision"], commit)
    expected = (encoder.config.model_revision, encoder.config.reference_commit)
    if found != expected:
        raise ValueError(f"{refs} describes the revisions {found}, but the encoder is {expected}")
    return Provenance(values["model.safetensors sha256"], commit)


class LoRAAdapter(BaseModel):
    """A named, self-describing bundle of LoRA weights and metadata."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    name: Name
    config: LoRAConfig
    #: By module path, what ``LoRALinear.get_lora_weights`` returns. Not in the JSON file.
    weights: Annotated[dict[str, dict[str, Any]], Field(exclude=True, min_length=1, repr=False)]
    modality: str
    #: The model's name and revision on Hugging Face, which ``apply_adapter`` checks.
    encoder_name: str
    encoder_revision: str
    encoder_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    encoder_repo_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    created_at: AwareDatetime = Field(
        default_factory=lambda: datetime.datetime.now(datetime.UTC).replace(microsecond=0)
    )
    #: Dataset, epochs, loss and so on. Any JSON value is allowed.
    training_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    notes: str = ""

    @field_validator("weights")
    @classmethod
    def _are_matrices(cls, weights: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for path, entry in weights.items():
            a, b = entry["A"], entry["B"]
            if a.dtype != np.float32 or b.dtype != np.float32:
                raise ValueError(f"{path}: A and B must be float32, not {a.dtype} and {b.dtype}")
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"{path}: A or B has values that are not finite")
        return weights

    @model_validator(mode="after")
    def _weights_fit_the_config(self) -> Self:
        for path, entry in self.weights.items():
            ranks = entry["A"].shape[1:], entry["B"].shape[:-1]
            if ranks != ((self.config.rank,), (self.config.rank,)):
                raise ValueError(f"{path}: A and B do not have rank {self.config.rank}")
            if entry["scaling"] != self.config.scaling():
                raise ValueError(f"{path}: the scaling is not that of the configuration")
        return self

    @classmethod
    def from_encoder(
        cls,
        name: str,
        encoder: Encoder,
        *,
        training_metadata: Mapping[str, Any] | None = None,
        notes: str = "",
        refs: str | Path = REFS,
    ) -> Self:
        """Copy the LoRA weights out of an encoder that ``inject_lora`` returned."""
        layers = lora_layers(encoder)
        if not layers:
            raise ValueError("the encoder has no LoRA layers")
        provenance = read_provenance(encoder, refs)
        return cls(
            name=name,
            config=next(iter(layers.values())).config,
            weights={path: layer.get_lora_weights() for path, layer in layers.items()},
            modality=encoder.config.input.modality,
            encoder_name=encoder.config.model_name,
            encoder_revision=encoder.config.model_revision,
            encoder_sha=provenance.encoder_sha,
            encoder_repo_sha=provenance.encoder_repo_sha,
            training_metadata=dict(training_metadata or {}),
            notes=notes,
        )

    def save(self, path: str | Path) -> None:
        """Write ``adapter.json`` and ``weights.npz`` to the folder ``path``.

        An adapter that is already there is replaced. The files hold no encoder weights.
        """
        shapes = {
            module: {key: list(entry[key].shape) for key in ("A", "B")}
            for module, entry in self.weights.items()
        }
        # Before anything is written, because it fails for values that JSON cannot hold.
        text = json.dumps({**self.model_dump(mode="json"), "modules": shapes}, indent=2)
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{module}/{key}": entry[key]
            for module, entry in self.weights.items()
            for key in ("A", "B")
        }
        np.savez_compressed(folder / WEIGHTS_FILE, **arrays)
        (folder / METADATA_FILE).write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read what ``save`` wrote. ``ValueError`` if the two files do not fit together."""
        folder = Path(path)
        values = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
        config = LoRAConfig.model_validate(values["config"])
        shapes = {
            f"{module}/{key}": tuple(shape)
            for module, entry in values.pop("modules").items()
            for key, shape in entry.items()
        }
        with np.load(folder / WEIGHTS_FILE) as file:
            arrays = {name: file[name] for name in file.files}
        if {name: array.shape for name, array in arrays.items()} != shapes:
            raise ValueError(f"{WEIGHTS_FILE} in {folder} does not hold what {METADATA_FILE} lists")
        settings = {"rank": config.rank, "alpha": config.alpha, "scaling": config.scaling()}
        modules = [name.removesuffix("/A") for name in arrays if name.endswith("/A")]
        weights = {
            module: {"A": arrays[f"{module}/A"], "B": arrays[f"{module}/B"], **settings}
            for module in modules
        }
        return cls(**values, weights=weights)

    def deltas(self) -> dict[str, npt.NDArray[np.float64]]:
        """The change of each adapted kernel, ``A @ B * scaling``, by module path."""
        return {
            path: entry["A"].astype(np.float64) @ entry["B"].astype(np.float64) * entry["scaling"]
            for path, entry in self.weights.items()
        }

    def total_params(self) -> int:
        """How many numbers A and B hold in all modules."""
        return sum(entry[key].size for entry in self.weights.values() for key in ("A", "B"))

    def byte_size(self) -> int:
        """The size of these numbers in memory. ``weights.npz`` is compressed."""
        return sum(entry[key].nbytes for entry in self.weights.values() for key in ("A", "B"))


class AdapterRegistry:
    """The adapters in one folder, such as ``outputs/adapters``, by name."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def add(self, adapter: LoRAAdapter, *, overwrite: bool = False) -> Path:
        """Save an adapter, and return its folder. ``FileExistsError`` if the name is taken."""
        folder = self.root / adapter.name
        if folder.exists() and not overwrite:
            raise FileExistsError(f"there already is an adapter {adapter.name!r} in {self.root}")
        adapter.save(folder)
        return folder

    def get(self, name: str) -> LoRAAdapter:
        """Load an adapter. ``KeyError`` if there is none with this name."""
        if name not in self.list():
            raise KeyError(f"no adapter {name!r} in {self.root}, only {self.list()}")
        return LoRAAdapter.load(self.root / name)

    def list(self) -> list[str]:
        """The names of all adapters, sorted."""
        return sorted(file.parent.name for file in self.root.glob(f"*/{METADATA_FILE}"))

    def compare(self, name_a: str, name_b: str) -> dict[str, Any]:
        """How far apart the weight changes of two adapters are.

        ``modules`` has an entry for each layer that both adapt, and ``overall`` treats these
        layers as one long vector. Both give the Frobenius norm of each adapter's change and
        of their difference, and the cosine similarity of the changes: 1 is the same
        direction, 0 unrelated, and ``None`` undefined because one of them is zero.

        The changes are compared and not A and B, because many pairs of A and B give the
        same change. ``ValueError`` if the adapters belong to different encoder weights.
        """
        a, b = self.get(name_a), self.get(name_b)
        if a.encoder_sha != b.encoder_sha:
            raise ValueError(f"{name_a} and {name_b} were made for different encoder weights")
        first, second = a.deltas(), b.deltas()
        shared = [path for path in first if path in second]
        same = [path for path in shared if first[path].shape == second[path].shape]

        def join(deltas: Mapping[str, npt.NDArray[np.float64]]) -> npt.NDArray[np.float64]:
            return np.concatenate([np.zeros(0), *(deltas[path].ravel() for path in same)])

        return {
            "adapters": [name_a, name_b],
            "modalities": [a.modality, b.modality],
            "overall": _difference(join(first), join(second)),
            "modules": {path: _difference(first[path], second[path]) for path in same},
            "only_in_a": [path for path in first if path not in second],
            "only_in_b": [path for path in second if path not in first],
            "different_shapes": [path for path in shared if path not in same],
        }


def _difference(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> dict[str, float | None]:
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    cosine = float(np.sum(a * b)) / (norm_a * norm_b) if norm_a and norm_b else None
    return {
        "norm_a": norm_a,
        "norm_b": norm_b,
        "norm_difference": float(np.linalg.norm(a - b)),
        "cosine_similarity": cosine,
    }


def apply_adapter(encoder: Encoder, adapter: LoRAAdapter) -> Encoder:
    """An encoder that uses a saved adapter.

    A plain ``encoder`` is not modified: the result is a copy with LoRA layers. An encoder
    that already has fitting LoRA layers gets the adapter's weights in place and is returned
    itself, which makes switching between adapters fast.

    ``ValueError`` if the adapter was made for another modality or other encoder weights, or
    if the LoRA layers do not fit.
    """
    config = encoder.config
    made_for = (adapter.encoder_name, adapter.encoder_revision, adapter.modality)
    given = (config.model_name, config.model_revision, config.input.modality)
    if made_for != given:
        raise ValueError(f"adapter {adapter.name!r} was made for {made_for}, not for {given}")
    adapted = encoder if lora_layers(encoder) else inject_lora(encoder, adapter.config)
    layers = lora_layers(adapted)
    settings = {(layer.rank, layer.scaling) for layer in layers.values()}
    if layers.keys() != adapter.weights.keys() or settings != {
        (adapter.config.rank, adapter.config.scaling())
    }:
        raise ValueError(f"the LoRA layers do not fit adapter {adapter.name!r}")
    for path, layer in layers.items():
        layer.set_lora_weights(adapter.weights[path])
    return adapted
