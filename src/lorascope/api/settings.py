"""The settings of the API, from environment variables such as ``LORASCOPE_PORT``."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

UNKNOWN = "unknown"
Count = Annotated[int, Field(ge=1)]


def _pinned_commit() -> str:
    """The commit of the reference code, which Phase 1 recorded."""
    file = Path.home() / "refs/universal-brain.pin"
    return file.read_text(encoding="utf-8").strip() if file.is_file() else UNKNOWN


class APISettings(BaseSettings):
    """Every field can be set with an environment variable or a line in ``.env``: its name in
    capital letters after ``LORASCOPE_``."""

    model_config = SettingsConfigDict(
        env_prefix="LORASCOPE_", env_file=".env", extra="ignore", frozen=True
    )

    host: str = Field(
        default="0.0.0.0", description="Address to listen on. 0.0.0.0 is every interface"
    )
    port: int = Field(default=8000, ge=0, le=65535, description="Port to listen on")
    log_level: Literal["debug", "info", "warning", "error"] = Field(
        default="info", description="Least severe level that is logged"
    )
    tracking_uri: str = Field(
        default="file:./mlruns", description="MLflow store with runs and models"
    )
    data_root: Path = Field(default=Path("data"), description="Folder of the DVC-tracked corpus")
    manifest_path: Path = Field(
        default=Path("data/manifest.json"), description="Description of the corpus, from Phase 4"
    )
    encoder_weights_dir: Path = Field(
        default_factory=lambda: Path.home() / "refs" / "weights",
        description="Folder that holds `<model name>-npz/encoder.npz`",
    )
    adapter_cache_size: Count = Field(default=8, description="Adapted encoders kept in memory")
    encoder_cache_size: Count = Field(default=4, description="Frozen encoders kept in memory")
    probe_default_batch_size: Count = Field(
        default=8, description="Windows per request if the request names no `batch_size`"
    )
    max_batch_size: Annotated[int, Field(ge=1, le=32)] = Field(
        default=32, description="Most windows per request. Requests can never have more than 32"
    )
    request_id_header: str = Field(
        default="X-Request-ID", description="Header with the request's ID"
    )
    git_sha: str = Field(default=UNKNOWN, description="Commit of this code. `make api` sets it")
    git_dirty: bool = Field(default=False, description="Whether this code has uncommitted changes")
    encoder_repo_sha: str = Field(
        default_factory=_pinned_commit,
        description="Commit of the reference code, by default from `~/refs/universal-brain.pin`",
    )
    api_version: str = Field(
        default="0.1.0", description="Version in `/version` and the OpenAPI schema"
    )

    latest_alias: str = Field(
        default="newest",
        description="The MLflow alias that `latest` stands for, which MLflow reserves",
    )
    metadata_ttl_s: float = Field(
        default=60, ge=0, description="Seconds until a change made outside the API is noticed"
    )
    probe_experiment: str = Field(
        default="lorascope/api", description="MLflow experiment for requests with `log_to_mlflow`"
    )
    artifact_dir: Path = Field(
        default=Path("outputs/api-artifacts"), description="Folder for the files that probes write"
    )
    kept_results: Count = Field(default=200, description="Requests whose files are kept there")
    download_dir: Path = Field(
        default=Path("outputs/api-adapter-cache"),
        description="Folder for downloads, if MLflow's files are not on this machine",
    )
    max_artifact_mb: Count = Field(
        default=50, description="Largest artifact that the API passes on"
    )


@lru_cache
def get_settings() -> APISettings:
    """The settings of this process, read once."""
    return APISettings()
