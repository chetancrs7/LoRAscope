"""Every request and response of the API: what is accepted, and what is refused."""

import pytest
from pydantic import BaseModel, ValidationError

from lorascope.api import schemas
from lorascope.api.schemas import (
    AdapterRef,
    AliasRequest,
    CKARequest,
    CompareRequest,
    ConditionRef,
    RequestModel,
    RunProbeRequest,
)

pytestmark = pytest.mark.unit

A, B, C = {"name": "one"}, {"name": "two", "version": "3"}, {"name": "rest"}
TIME = "2026-12-31T10:00:00Z"
RUN = {"run_id": "r", "experiment_id": "1", "run_name": None, "status": "FINISHED"}

#: A valid example of every model.
VALID = {
    "ConditionRef": {"name": "rest", "split": "test", "batch_size": 32, "seed": 0},
    "AdapterRef": {"name": "one", "version": "2"},
    "AliasRequest": {"version": "2", "alias": "production"},
    "CKARequest": {"adapter_a": A, "condition": C, "layer_names": ["output"], "kernel": "rbf"},
    "CompareRequest": {"adapter_a": A, "adapter_b": B, "condition": C, "include": ["cka"]},
    "RunProbeRequest": {
        "adapter": A,
        "condition": C,
        "probe_config": {"cka": {"kernel": "rbf"}, "layer_ablation": {"enabled": True}},
        "log_to_mlflow": True,
    },
    "AdapterSummary": {
        **{key: "x" for key in ("name", "version", "encoder_sha", "encoder_repo_sha", "modality")},
        **{key: 1 for key in ("rank", "alpha", "total_params", "byte_size")},
        **{"aliases": ["newest"], "registered_at": TIME, "run_id": None, "config_hash": None},
        "tags": {"a": "b"},
    },
    "RunSummary": {**RUN, "start_time": TIME, "end_time": None, "metrics": {}, "tags": {}},
    "CKAResponse": {
        "adapter_a": "one@1",
        "adapter_b": None,
        "condition": "rest",
        "per_layer": {"output": 0.5},
        "matrix": [[0.5]],
        "layer_order": ["output"],
    },
    "CompareResponse": {
        "adapter_a": "one@1",
        "adapter_b": "two@1",
        "condition": "rest",
        "metrics": {"cka": {"output": 0.5}},
        "artifacts": {"summary.json": "/api/artifacts/x/summary.json"},
        "summary": "text",
    },
    "RunProbeResponse": {
        "adapter": "one@1",
        "condition": "rest",
        "metrics": {"cka/output": 0.5},
        "artifacts": {},
        "run_id": None,
    },
    "ProbeMetricsResponse": {
        "run_id": "r",
        "probe_metrics": {"probe/cka/output": 0.5},
        "step_series": {"probe/cka/output": [[0, 0.5]]},
        "artifact_paths": [],
    },
    "ArtifactResponse": {
        **{key: "x" for key in ("run_id", "path", "content_type", "download_url")},
        "size_bytes": 1,
    },
    "HealthResponse": {"status": "ok", "uptime_seconds": 1.5},
    "ReadinessResponse": {
        "status": "ready",
        "mlflow_reachable": True,
        "manifest_loaded": True,
        "encoder_weights_present": True,
    },
    "VersionResponse": {
        **{key: "x" for key in ("api_version", "git_sha", "encoder_repo_sha")},
        "git_dirty": False,
        "mlflow_tracking_uri": "file:./mlruns",
    },
    "ErrorResponse": {"error": "x", "code": "not_found", "request_id": None},
}
MODELS = {
    name: model
    for name, model in vars(schemas).items()
    if isinstance(model, type)
    and issubclass(model, BaseModel)
    and model.__module__ == schemas.__name__
}
REQUESTS = [n for n, m in MODELS.items() if issubclass(m, RequestModel) and m is not RequestModel]


def test_there_is_an_example_of_every_model():
    assert set(VALID) == set(MODELS) - {"RequestModel"}


@pytest.mark.parametrize("name", VALID)
def test_examples_are_valid(name):
    model = MODELS[name].model_validate(VALID[name])
    assert MODELS[name].model_validate_json(model.model_dump_json(exclude_unset=True)) == model


@pytest.mark.parametrize("name", VALID)
def test_required_fields(name):
    """The error names the field that is missing."""
    required = [key for key, field in MODELS[name].model_fields.items() if field.is_required()]
    assert required
    for field in required:
        values = {key: value for key, value in VALID[name].items() if key != field}
        with pytest.raises(ValidationError) as caught:
            MODELS[name].model_validate(values)
        assert [error["loc"] for error in caught.value.errors()] == [(field,)]


@pytest.mark.parametrize("name", REQUESTS)
def test_requests_refuse_unknown_fields(name):
    for field in ("signal", "inputs", "x"):
        with pytest.raises(ValidationError) as caught:
            MODELS[name].model_validate({**VALID[name], field: [[0.1]]})
        assert [(e["loc"], e["type"]) for e in caught.value.errors()] == [
            ((field,), "extra_forbidden")
        ]


def test_every_field_of_a_request_is_described():
    for name in REQUESTS:
        for key, field in MODELS[name].model_fields.items():
            if key not in ("adapter", "adapter_a", "condition"):  # the type describes itself
                assert field.description or field.metadata, (name, key)


@pytest.mark.parametrize(
    ("model", "values", "field"),
    [
        (ConditionRef, {"split": "all"}, "split"),
        (ConditionRef, {"batch_size": 0}, "batch_size"),
        (ConditionRef, {"batch_size": 33}, "batch_size"),
        (ConditionRef, {"seed": -1}, "seed"),
        (ConditionRef, {"sample_indices": []}, "sample_indices"),
        (ConditionRef, {"sample_indices": [*range(33)]}, "sample_indices"),
        (ConditionRef, {"sample_indices": [-1]}, "sample_indices"),
        (ConditionRef, {"sample_indices": [1, 1]}, "sample_indices"),
        (ConditionRef, {"name": "../data"}, "name"),
        (ConditionRef, {"name": ""}, "name"),
        (AdapterRef, {"name": "a' OR name='b"}, "name"),
        (AdapterRef, {"name": "models:/a"}, "name"),
        (AdapterRef, {"version": "latest"}, "version"),
        (AdapterRef, {"version": "0"}, "version"),
        (AdapterRef, {"version": None, "alias": None}, "version"),
        (AdapterRef, {"alias": "latest"}, "version"),
        (AliasRequest, {"alias": "a/b"}, "alias"),
        (AliasRequest, {"version": 2}, "version"),
        (CKARequest, {"kernel": "poly"}, "kernel"),
        (CKARequest, {"layer_names": []}, "layer_names"),
        (CKARequest, {"condition": {**C, "batch_size": 99}}, "batch_size"),
        (CompareRequest, {"include": []}, "include"),
        (CompareRequest, {"include": ["jsd"]}, "include"),
        (RunProbeRequest, {"probe_config": {"output_dir": "/tmp"}}, "output_dir"),
        (RunProbeRequest, {"probe_config": {"max_tokens": 10**6}}, "max_tokens"),
        (RunProbeRequest, {"probe_config": {"cka": {"sigma": 0}}}, "sigma"),
    ],
)
def test_invalid_values_are_refused(model, values, field):
    """And the message names the field."""
    with pytest.raises(ValidationError) as caught:
        model.model_validate({**VALID[model.__name__], **values})
    assert field in str(caught.value)


def test_an_adapter_is_named_by_version_or_alias():
    assert AdapterRef(name="a").alias == "latest"
    assert AdapterRef(name="a", alias="best").version is None
    by_version = AdapterRef(name="a", version="2")
    assert (by_version.version, by_version.alias) == ("2", None)
    assert AdapterRef(name="a", version="2", alias=None) == by_version
