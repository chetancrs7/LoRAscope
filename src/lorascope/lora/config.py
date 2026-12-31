"""The settings of a LoRA adapter."""

import math
from pathlib import Path
from typing import Annotated, Literal, Self

from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, model_validator

InitName = Literal["zeros", "normal", "kaiming_uniform", "xavier_uniform"]


class LoRAConfig(BaseModel):
    """How LoRA layers are built, and which layers of the encoder get one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: Annotated[int, Field(ge=1)] = 8
    alpha: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 16.0
    #: Applied to the input of the LoRA path only, and only in training.
    dropout: Annotated[float, Field(ge=0, le=0.5)] = 0.0
    #: Names such as ``wq``, which match that layer in every block, or whole paths such as
    #: ``block_0/attention/wq``. ``Encoder.lora_targets()`` lists the paths.
    target_modules: Annotated[list[str], Field(min_length=1)]
    use_rslora: bool = False
    init_a: InitName = "kaiming_uniform"
    #: Anything but zeros makes a new adapter change the encoder before any training.
    init_b: InitName = "zeros"

    @model_validator(mode="after")
    def _can_learn(self) -> Self:
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("a target module is listed twice")
        if self.init_a == self.init_b == "zeros":
            raise ValueError("init_a and init_b cannot both be zeros: no gradient would flow")
        return self

    def scaling(self) -> float:
        """The factor that multiplies the LoRA path: ``alpha / rank``.

        With ``use_rslora`` it is ``alpha / sqrt(rank)``. The weight change that an adapter
        stands for is ``A @ B * scaling``, so A and B mean nothing without this number.

        Dividing by the rank keeps the size of the update roughly the same when only the
        rank changes. The square root (rank-stabilised LoRA) keeps larger ranks from
        learning ever more slowly.
        """
        return self.alpha / (math.sqrt(self.rank) if self.use_rslora else self.rank)


def load_lora_config(path: str | Path) -> LoRAConfig:
    """Read one of the files in ``configs/lora/``."""
    return LoRAConfig.model_validate(OmegaConf.to_container(OmegaConf.load(path), resolve=True))
