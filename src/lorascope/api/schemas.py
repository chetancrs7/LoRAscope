"""Every request and response of the API. The descriptions become the OpenAPI schema."""

from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lorascope.probes.config import Comparison, ProbeConfig

#: What MLflow allows too, without anything that has a meaning in a path or a filter.
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
#: The most tokens that CKA and Procrustes may compare. RBF needs the square of it in memory.
MAX_TOKENS = 4096

Name = Annotated[str, Field(pattern=NAME_PATTERN)]
Version = Annotated[str, Field(pattern=r"^[1-9][0-9]{0,8}$", description="Version number")]
LayerNames = Annotated[list[Annotated[str, Field(max_length=100)]], Field(min_length=1)]
ArtifactLinks = Annotated[
    dict[str, str], Field(description="Address of every written file on this API, by file name")
]


class RequestModel(BaseModel):
    """Rejects unknown fields, so that a misspelt one cannot go unnoticed."""

    model_config = ConfigDict(extra="forbid")


# Requests


class ConditionRef(RequestModel):
    """Which recordings to use. The API reads them itself: it never accepts signals."""

    name: Name = Field(
        description="Condition name from data/manifest.json", examples=["eeg_rest_pd"]
    )
    split: Literal["train", "val", "test"] = Field(default="val", description="Part of the corpus")
    batch_size: int = Field(default=8, ge=1, le=32, description="Number of windows")
    seed: int = Field(default=42, ge=0, lt=2**32, description="Chooses the windows")
    sample_indices: (
        Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1, max_length=32)] | None
    ) = Field(
        default=None,
        description="Explicit window indices, which replace batch_size and seed. If null, "
        "windows are sampled randomly with the seed",
    )

    @model_validator(mode="after")
    def _indices_differ(self) -> Self:
        indices = self.sample_indices
        if indices is not None and len(set(indices)) != len(indices):
            raise ValueError("sample_indices has duplicates")
        return self


class AdapterRef(RequestModel):
    """A registered adapter, by version or by alias. The default is the alias ``latest``."""

    name: Name = Field(
        description="Name of the registered model", examples=["lorascope-eeg_rest_pd"]
    )
    version: Version | None = Field(default=None, description="Version number, or null")
    alias: Name | None = Field(default="latest", description="Alias, ignored if version is given")

    @model_validator(mode="after")
    def _one_of_both(self) -> Self:
        if self.version is not None:
            if self.alias is not None and "alias" in self.model_fields_set:
                raise ValueError("give either version or alias, not both")
            self.alias = None
        elif self.alias is None:
            raise ValueError("give a version or an alias")
        return self


class AliasRequest(RequestModel):
    version: Version = Field(description="The version that the alias will point to")
    alias: Name = Field(
        description="The alias to create or move. `latest` moves the default",
        examples=["production"],
    )


class CKARequest(RequestModel):
    adapter_a: AdapterRef
    adapter_b: AdapterRef | None = Field(
        default=None, description="If null, compare against the frozen base encoder"
    )
    condition: ConditionRef
    layer_names: LayerNames | None = Field(
        default=None,
        description="Layers to compare. Null is every attention and MLP output and the final "
        "output",
        examples=[["block_0/attention", "block_5/mlp", "output"]],
    )
    kernel: Literal["linear", "rbf"] = Field(default="linear", description="Kernel of the CKA")
    log_to_mlflow: bool = Field(default=False, description="Keep the result as a new MLflow run")


class CompareRequest(RequestModel):
    adapter_a: AdapterRef
    adapter_b: AdapterRef = Field(description="Must not be the same version as adapter_a")
    condition: ConditionRef
    layer_names: LayerNames | None = Field(default=None, description="As for /probes/cka")
    include: Annotated[list[Comparison], Field(min_length=1)] = Field(
        default=["cka", "procrustes", "delta_similarity"],
        description="Which comparisons to compute. linear_probe needs at least 3 windows of "
        "every label",
    )


class RunProbeRequest(RequestModel):
    adapter: AdapterRef
    condition: ConditionRef
    probe_config: ProbeConfig | None = Field(
        default=None,
        description="Settings of the probes; see docs/probes.md. The batch comes from "
        "`condition`, and the probes run once, so `enabled`, `batch_size`, `every_n_steps` and "
        "`linear_probe.max_windows` have no effect. "
        "`output_dir` is not allowed",
    )
    log_to_mlflow: bool = Field(default=False, description="Keep the result as a new MLflow run")

    @model_validator(mode="after")
    def _server_decides_about_resources(self) -> Self:
        if self.probe_config is not None:
            if "output_dir" in self.probe_config.model_fields_set:
                raise ValueError("probe_config.output_dir cannot be set by a request")
            if self.probe_config.max_tokens > MAX_TOKENS:
                raise ValueError(f"probe_config.max_tokens must be at most {MAX_TOKENS}")
        return self


# Responses


class AdapterSummary(BaseModel):
    """One version of a registered adapter."""

    name: str = Field(description="Name of the registered model")
    version: str
    aliases: list[str] = Field(description="Aliases that point to this version in MLflow")
    registered_at: datetime
    run_id: str | None = Field(description="The training run")
    encoder_sha: str = Field(description="SHA-256 of the encoder weights it was trained on")
    encoder_repo_sha: str = Field(description="Commit of the encoder's reference code")
    modality: str
    rank: int
    alpha: float
    total_params: int = Field(description="Number of values in all A and B matrices")
    byte_size: int = Field(description="Their size in memory")
    config_hash: str | None = Field(description="Hash of the training settings")
    tags: dict[str, str] = Field(description="Tags of this version in MLflow")


class RunSummary(BaseModel):
    """An MLflow run, with the metrics of its probes and its final metrics only."""

    run_id: str
    experiment_id: str
    run_name: str | None
    status: str = Field(examples=["FINISHED"])
    start_time: datetime
    end_time: datetime | None
    metrics: dict[str, float] = Field(
        description="Last value of every metric that starts with `probe/` or `final_`"
    )
    tags: dict[str, str]


class CKAResponse(BaseModel):
    adapter_a: str = Field(description="As name@version", examples=["lorascope-eeg_rest_pd@1"])
    adapter_b: str | None = Field(description="As name@version, or null for the frozen encoder")
    condition: str
    per_layer: dict[str, float] = Field(
        description="Each layer compared with itself: the diagonal of the matrix"
    )
    matrix: list[list[float]] = Field(
        description="Rows are layers of adapter_a, columns are layers of adapter_b. It is "
        "symmetric with a diagonal of 1 only if both give the same activations"
    )
    layer_order: list[str] = Field(description="Names of the rows and of the columns")
    run_id: str | None = Field(
        default=None, description="If logged to MLflow; null for ephemeral queries"
    )
    artifacts: ArtifactLinks = Field(default_factory=dict)


class CompareResponse(BaseModel):
    adapter_a: str = Field(description="As name@version")
    adapter_b: str = Field(description="As name@version")
    condition: str
    metrics: dict[str, dict[str, float]] = Field(
        description="By comparison, and then by layer or module. linear_probe has the accuracy "
        "of both as a/<layer> and b/<layer>, and chance",
        examples=[{"cka": {"block_0/attention": 0.87}, "delta_similarity": {"overall": 0.25}}],
    )
    artifacts: ArtifactLinks
    summary: str = Field(description="One-paragraph natural-language summary")


class RunProbeResponse(BaseModel):
    adapter: str = Field(description="As name@version")
    condition: str
    metrics: dict[str, float] = Field(description="Named as in docs/probes.md, without probe/")
    artifacts: ArtifactLinks
    run_id: str | None = Field(description="The new MLflow run, if log_to_mlflow was set")


class ProbeMetricsResponse(BaseModel):
    run_id: str
    probe_metrics: dict[str, float] = Field(description="Last value of every `probe/` metric")
    step_series: dict[str, list[tuple[int, float]]] = Field(
        default_factory=dict,
        description="Metric history for probe/ keys: {metric: [[step, value], ...]}",
    )
    artifact_paths: list[str] = Field(description="Files below `probes/`")


class ArtifactResponse(BaseModel):
    run_id: str
    path: str
    content_type: str
    size_bytes: int
    download_url: str = Field(description="Address on this API")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    uptime_seconds: float


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    mlflow_reachable: bool
    manifest_loaded: bool
    encoder_weights_present: bool
    details: dict[str, str] = Field(
        default_factory=dict, description="Reasons for what is not ready, and the device in use"
    )


class VersionResponse(BaseModel):
    api_version: str
    git_sha: str
    git_dirty: bool
    encoder_repo_sha: str
    encoder_weights: list[str] = Field(
        default_factory=list, description="Modalities with weights present locally"
    )
    mlflow_tracking_uri: str = Field(description="Without the password, if it has one")


class ErrorResponse(BaseModel):
    """The body of every response with a status of 400 or more, except for /readyz."""

    error: str = Field(description="What went wrong, for people")
    code: str = Field(description="What went wrong, for programs", examples=["not_found"])
    request_id: str | None = Field(description="Also in the logs of the server")
    details: dict[str, Any] | None = Field(
        default=None, description="Depends on the code, such as `valid_layers`"
    )
