"""Puts the API together."""

import contextlib
import logging
import time
from collections.abc import AsyncIterator

import tensorflow as tf
from fastapi import FastAPI

from lorascope.api import routes_adapters, routes_health, routes_probes, routes_runs
from lorascope.api.cache import AdapterCache, EncoderCache
from lorascope.api.corpus import Corpus
from lorascope.api.deps import ComputeQueue
from lorascope.api.errors import register_exception_handlers
from lorascope.api.middleware import RequestIDMiddleware, TimingMiddleware, instrument
from lorascope.api.probing import ProbeService
from lorascope.api.registry import AdapterRegistryClient
from lorascope.api.settings import APISettings, get_settings

logger = logging.getLogger(__name__)

DESCRIPTION = (
    "Mechanistic analysis plane for LoRA-adapted brain foundation models. Provides adapter "
    "resolution, on-demand probing (CKA, Procrustes, attention divergence, linear probing, "
    "weight-delta structure), and MLflow run retrieval. Does not accept raw brain signals; data "
    "is resolved server-side from the DVC-tracked corpus."
)
TAGS = [
    {"name": "health", "description": "Liveness, readiness, version"},
    {"name": "adapters", "description": "Adapter registry and alias management"},
    {"name": "probes", "description": "On-demand mechanistic probing"},
    {"name": "runs", "description": "MLflow run and artifact retrieval"},
]


def create_app(settings: APISettings | None = None) -> FastAPI:
    """An app that has loaded no encoder yet and has not talked to MLflow."""
    settings = settings or get_settings()
    app = FastAPI(
        title="LoRAscope Analysis API",
        description=DESCRIPTION,
        version=settings.api_version,
        license_info={"name": "MIT", "identifier": "MIT"},
        contact={"name": "LoRAscope"},
        openapi_tags=TAGS,
        lifespan=_lifespan,
    )
    state = app.state
    state.started = time.monotonic()
    state.settings = settings
    state.registry = AdapterRegistryClient(
        settings.tracking_uri,
        latest_alias=settings.latest_alias,
        ttl_s=settings.metadata_ttl_s,
        download_dir=settings.download_dir,
        max_artifact_mb=settings.max_artifact_mb,
    )
    state.corpus = Corpus(
        settings.manifest_path,
        settings.data_root,
        default_size=settings.probe_default_batch_size,
        max_size=settings.max_batch_size,
    )
    state.encoder_cache = EncoderCache(settings.encoder_weights_dir, settings.encoder_cache_size)
    state.adapter_cache = AdapterCache(
        state.encoder_cache, settings.adapter_cache_size, state.registry.load_adapter
    )
    state.probe_service = ProbeService(
        settings, state.registry, state.corpus, state.encoder_cache, state.adapter_cache
    )
    state.compute_queue = ComputeQueue()

    for module in (routes_health, routes_adapters, routes_probes, routes_runs):
        app.include_router(module.router)
    register_exception_handlers(app, settings.request_id_header)
    instrument(app)
    app.add_middleware(TimingMiddleware)
    app.add_middleware(RequestIDMiddleware, header=settings.request_id_header)  # the outermost
    return app


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        # Otherwise TensorFlow would take all of its memory at once.
        if not tf.config.experimental.get_memory_growth(gpu):
            tf.config.experimental.set_memory_growth(gpu, True)
    if not gpus:
        logger.warning("TensorFlow finds no GPU: probes run on the CPU")
    yield
    app.state.adapter_cache.clear()
    app.state.encoder_cache.clear()
    app.state.registry.close()
