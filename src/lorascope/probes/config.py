"""The settings of the probes: the section ``probes`` in ``configs/train/base.yaml``."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from lorascope.data.config import StrictModel

Count = Annotated[int, Field(ge=1)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
#: The ways to compare two adapters with each other.
Comparison = Literal["cka", "procrustes", "delta_similarity", "linear_probe"]


class CKAConfig(StrictModel):
    kernel: Literal["linear", "rbf"] = "linear"
    #: The width of the RBF kernel, as a multiple of the median distance between tokens.
    sigma: Positive = 1.0


class ProcrustesConfig(StrictModel):
    enabled: bool = True


class AttentionDivergenceConfig(StrictModel):
    enabled: bool = True
    #: One metric per block, or one per attention head. The artifact always has every head.
    reduce: Literal["mean", "per_head"] = "mean"


class LinearProbeConfig(StrictModel):
    enabled: bool = True
    C: Positive = 1.0
    cv_folds: Annotated[int, Field(ge=2)] = 3
    pooling: Literal["mean", "last"] = "mean"
    #: How many validation windows are classified. ``batch_size`` would be far too few.
    max_windows: Count = 256


class WeightDeltaConfig(StrictModel):
    enabled: bool = True
    #: How the norms of a block's modules are combined into the block's importance.
    aggregate: Literal["sum", "mean"] = "sum"


class LayerAblationConfig(StrictModel):
    enabled: bool = False
    #: Numbers of blocks. -1 stands for the patch projection in front of them.
    layer_indices: Literal["all"] | tuple[Annotated[int, Field(ge=-1)], ...] = "all"
    batch_size: Count = 4


class ProbeConfig(StrictModel):
    """Which probes run, when, and on how much data. CKA always runs."""

    enabled: bool = True
    every_n_steps: Count = 200
    #: Validation windows for all probes but the linear one.
    batch_size: Count = 8
    #: The tokens of these windows are the examples that CKA and Procrustes compare. If there
    #: are more than this, evenly spaced ones are taken.
    max_tokens: Annotated[int, Field(ge=2)] = 4096
    #: None stands for the attention and MLP output of every block, and the final output.
    layer_names: Annotated[tuple[str, ...], Field(min_length=1)] | None = None
    #: The newest files of every run or adapter are in a folder of their own in here.
    output_dir: Path = Path("outputs/probes")
    cka: CKAConfig = CKAConfig()
    procrustes: ProcrustesConfig = ProcrustesConfig()
    attention_divergence: AttentionDivergenceConfig = AttentionDivergenceConfig()
    linear_probe: LinearProbeConfig = LinearProbeConfig()
    weight_delta: WeightDeltaConfig = WeightDeltaConfig()
    layer_ablation: LayerAblationConfig = LayerAblationConfig()

    @model_validator(mode="after")
    def _names_are_unique(self) -> Self:
        names = self.layer_names
        if names is not None and len(set(names)) != len(names):
            raise ValueError("layer_names has duplicates")
        return self
