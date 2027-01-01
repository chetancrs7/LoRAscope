"""Composes the settings of a training run with Hydra, and checks them with Pydantic.

``python -m lorascope.training.config -c configs/train/base.yaml condition=<name>`` prints the
resolved settings.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import ConfigDict, Field, field_validator, model_validator

from lorascope.data.config import ConditionConfig, StrictModel
from lorascope.lora.config import LoRAConfig
from lorascope.probes.config import ProbeConfig

Count = Annotated[int, Field(ge=1)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
#: A name that is also safe as a folder name.
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class ObjectiveConfig(StrictModel):
    """The arguments of ``MaskedReconstruction``."""

    model_config = ConfigDict(serialize_by_alias=True)

    target: Annotated[
        Literal["lorascope.training.objectives.MaskedReconstruction"], Field(alias="_target_")
    ]
    mask_ratio: Annotated[float, Field(gt=0, lt=1)]
    mask_strategy: Literal["random", "contiguous_blocks"]
    block_tokens: Count
    loss: Literal["mse", "smooth_l1"]
    space: Literal["latent_space", "input_space"]


class AuxHeadConfig(StrictModel):
    """The learning rate of the diagnostic classifier, which has its own optimizer."""

    lr: Positive


class TrackingConfig(StrictModel):
    backend: Literal["mlflow"]
    tracking_uri: str
    experiment_name: Annotated[str, Field(min_length=1)]
    run_name: Name  # also the adapter's name
    log_model: bool
    register_model: bool
    register_name: Name
    register_alias: Name
    extra_aliases: tuple[Name, ...]

    @field_validator("register_alias", "extra_aliases")
    @classmethod
    def _not_reserved(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        if "latest" in ([value] if isinstance(value, str) else value):
            raise ValueError("MLflow reserves the alias 'latest' for the newest version")
        return value

    @model_validator(mode="after")
    def _registers_what_it_logs(self) -> Self:
        if self.register_model and not self.log_model:
            raise ValueError("register_model needs log_model")
        return self


class ResolvedTrainConfig(StrictModel):
    """Every setting of a training run, without anything left to fill in."""

    condition: str
    data: ConditionConfig
    lora: LoRAConfig
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    max_steps: Count
    batch_size: Count
    optimizer: Literal["adamw"]
    lr: Positive
    weight_decay: Annotated[float, Field(ge=0)]
    warmup_steps: Annotated[int, Field(ge=0)]
    grad_clip_norm: Positive
    precision: Literal["float32"]
    eval_every_steps: Count
    save_every_steps: Count
    keep_last_k: Count | None
    checkpoint_dir: str
    encoder_weights: str
    objective: ObjectiveConfig
    aux_head: AuxHeadConfig | None
    tracking: TrackingConfig
    probes: ProbeConfig

    @field_validator("precision", mode="before")
    @classmethod
    def _supported(cls, value: Any) -> Any:
        if value == "mixed_float16":
            raise ValueError("the encoder, like its reference, does not support float16")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.condition != self.data.name:
            raise ValueError(f"condition {self.condition!r} has the data of {self.data.name!r}")
        if self.warmup_steps >= self.max_steps:
            raise ValueError("warmup_steps must be less than max_steps")
        return self

    def config_hash(self) -> str:
        """SHA-256 of the settings that determine the result: the reproducibility key.

        Paths, tracking and probes are left out, because neither they nor the time in
        ``checkpoint_dir`` change the adapter.
        """
        ignored: Any = {
            "checkpoint_dir": True,
            "encoder_weights": True,
            "tracking": True,
            "probes": True,
            "data": {"output"},
        }
        values = self.model_dump(mode="json", exclude=ignored)
        # A setting of Phase 6 that never had an effect. Without it, the adapters that were
        # trained then would seem to have other settings.
        values["probe_slots"] = []
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    def to_yaml(self) -> str:
        """The settings as a file that ``load_config`` can read again."""
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)


def _format(value: Any) -> str:
    """A Python value in the syntax of Hydra's overrides."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str | Path):
        return "'" + str(value).replace("'", r"\'") + "'"
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{_format(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list | tuple):
        return "[" + ",".join(map(_format, value)) + "]"
    return repr(value)


def load_config(path: str | Path, *arguments: str, **overrides: Any) -> ResolvedTrainConfig:
    """Compose, resolve and check the settings of a run.

    ``path`` is a file in ``configs/train/``, or the ``config.yaml`` of an earlier run.
    ``arguments`` are overrides as on the command line, such as ``"lora.rank=4"``, and
    ``overrides`` are the same as keywords. ``condition`` chooses the files in
    ``configs/data/`` and ``configs/lora/``.
    """
    path = Path(path).resolve()
    given = [*arguments, *(f"{key}={_format(value)}" for key, value in overrides.items())]
    config = OmegaConf.load(path)
    if "defaults" in config:
        # Hydra picks files by group. The condition is the choice of the group "data".
        given = [f"data{text[9:]}" if text.startswith("condition=") else text for text in given]
        with initialize_config_dir(str(path.parents[1]), version_base="1.3"):
            config = compose(f"{path.parent.name}/{path.stem}", overrides=given)
    else:
        OmegaConf.set_struct(config, True)
        config.merge_with_dotlist(given)
    return ResolvedTrainConfig.model_validate(
        OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    )


def config_from_args(description: str, argv: Sequence[str] | None = None) -> ResolvedTrainConfig:
    """The settings named on the command line."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-c", "--config", type=Path, required=True, help="the file to run")
    parser.add_argument("overrides", nargs="*", help="such as seed=1 lora.rank=4")
    arguments = parser.parse_args(argv)
    return load_config(arguments.config, *arguments.overrides)


if __name__ == "__main__":
    print(config_from_args("Print the resolved settings of a training run.").to_yaml(), end="")
