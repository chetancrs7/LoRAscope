# Analysis API

`lorascope.api` is an HTTP interface to what the earlier phases produced. It finds adapters in the
MLflow registry, runs probes on demand, and returns the metrics and files of MLflow runs. It is not for
inference: no endpoint returns the output of a model for data that a caller brings.

**The API never accepts recordings.** A request names a condition and how many windows to use, and the
server reads them from its own copy of the corpus. Unknown fields are refused, so a signal cannot
be sent by accident. Responses and logs hold no recordings and no subject IDs.

## Run it

Activate `dev-tf`, and then:

```bash
make api                                  # http://localhost:8000, interactive docs at /docs
LORASCOPE_HOST=127.0.0.1 make api         # only reachable from this machine
```

`make api` is `python -m lorascope.api` with the current Git commit, which `/version` reports.

> **There is no login.** By default, the server listens on all network interfaces, and anybody who
> reaches it can move aliases and start probes. Outside of a trusted network, set
> `LORASCOPE_HOST=127.0.0.1` or put a proxy with authentication in front.

The Docker stack runs the same server next to MLflow and TensorFlow Serving, and opens its port to this
machine only. See [deployment.md](deployment.md).

The server needs the data (`dvc pull` or `make data-all`), the converted encoder weights, and the
MLflow store with the adapters. `/readyz` says what is missing. Without a GPU, the probes run on the
CPU. The server logs a warning then, and `/readyz` shows the device.

## Settings

Each is an environment variable, or a line in a file `.env` in the working directory.

| Variable | Default | Meaning |
|---|---|---|
| `LORASCOPE_HOST` | `0.0.0.0` | Address to listen on. `0.0.0.0` is every interface |
| `LORASCOPE_PORT` | `8000` | Port to listen on |
| `LORASCOPE_LOG_LEVEL` | `info` | `debug`, `info`, `warning` or `error` |
| `LORASCOPE_TRACKING_URI` | `file:./mlruns` | MLflow store with runs and models |
| `LORASCOPE_DATA_ROOT` | `data` | Folder of the DVC-tracked corpus |
| `LORASCOPE_MANIFEST_PATH` | `data/manifest.json` | Description of the corpus |
| `LORASCOPE_ENCODER_WEIGHTS_DIR` | `~/refs/weights` | Folder with `universal-brain-xtiny-npz/encoder.npz` |
| `LORASCOPE_ADAPTER_CACHE_SIZE` | `8` | Adapted encoders kept in memory |
| `LORASCOPE_ENCODER_CACHE_SIZE` | `4` | Frozen encoders kept in memory |
| `LORASCOPE_PROBE_DEFAULT_BATCH_SIZE` | `8` | Windows, if a request has no `batch_size` |
| `LORASCOPE_MAX_BATCH_SIZE` | `32` | Most windows per request. It cannot be more than 32 |
| `LORASCOPE_REQUEST_ID_HEADER` | `X-Request-ID` | Header with the request's ID |
| `LORASCOPE_GIT_SHA` | `unknown` | Commit of the code. `make api` sets it |
| `LORASCOPE_GIT_DIRTY` | `false` | Whether the code has uncommitted changes. `make api` sets it |
| `LORASCOPE_ENCODER_REPO_SHA` | from `~/refs/universal-brain.pin` | Commit of the reference code |
| `LORASCOPE_API_VERSION` | `0.1.0` | Version in `/version` and in the OpenAPI schema |
| `LORASCOPE_LATEST_ALIAS` | `newest` | The MLflow alias that `latest` stands for |
| `LORASCOPE_METADATA_TTL_S` | `60` | Seconds until a change made outside the API is noticed |
| `LORASCOPE_PROBE_EXPERIMENT` | `lorascope/api` | MLflow experiment for requests with `log_to_mlflow` |
| `LORASCOPE_ARTIFACT_DIR` | `outputs/api-artifacts` | Folder for the files that probes write |
| `LORASCOPE_KEPT_RESULTS` | `200` | Requests whose files are kept there. Older ones are deleted |
| `LORASCOPE_DOWNLOAD_DIR` | `outputs/api-adapter-cache` | Adapters downloaded from a remote MLflow store |
| `LORASCOPE_MAX_ARTIFACT_MB` | `50` | Largest file that the API passes on |

## Endpoints

| Method and path | What it does |
|---|---|
| `GET /healthz` | Whether the process is alive |
| `GET /readyz` | Whether MLflow, the manifest and the weights are available |
| `GET /version` | Versions of the code and the encoder |
| `GET /metrics` | Metrics for Prometheus |
| `GET /adapters` | All adapters |
| `GET /adapters/{name}` | One adapter, by `?version=` or `?alias=` |
| `GET /adapters/{name}/versions` | All versions of an adapter |
| `POST /adapters/{name}/alias` | Creates or moves an alias |
| `GET /adapters/{name}/runs` | The runs that trained or probed an adapter |
| `POST /probes/cka` | CKA between two adapters, or an adapter and the frozen encoder |
| `POST /probes/compare` | Several comparisons of two adapters, with a summary |
| `POST /probes/run` | All probes on one adapter |
| `GET /api/artifacts/{result_id}/{name}` | A file that a probe wrote |
| `GET /runs/{run_id}` | One MLflow run |
| `GET /runs/{run_id}/probes` | The probe metrics of a run, with their history |
| `GET /runs/{run_id}/artifacts` | The files of a run |
| `GET /runs/{run_id}/artifacts/{path}` | One of these files |

`/docs` describes every field. `make openapi` writes the same description to `outputs/openapi.json`.
[probes.md](probes.md) explains what the numbers mean.

## Examples

These are real responses, shortened where there is a `…`. First run `API=http://localhost:8000`.

### Health

```bash
curl -s $API/healthz
```

```json
{
  "status": "ok",
  "uptime_seconds": 1.586
}
```

```bash
curl -s $API/readyz
```

```json
{
  "status": "ready",
  "mlflow_reachable": true,
  "manifest_loaded": true,
  "encoder_weights_present": true,
  "details": {
    "device": "GPU"
  }
}
```

```bash
curl -s $API/version
```

```json
{
  "api_version": "0.1.0",
  "git_sha": "e893271e…",
  "git_dirty": false,
  "encoder_repo_sha": "57091e44…",
  "encoder_weights": ["eeg", "fmri", "…"],
  "mlflow_tracking_uri": "file:./mlruns"
}
```

```bash
curl -s $API/metrics | grep '^http_request_duration_seconds_count'
```

```text
http_request_duration_seconds_count{handler="/healthz",method="GET"} 2.0
http_request_duration_seconds_count{handler="/readyz",method="GET"} 1.0
http_request_duration_seconds_count{handler="/version",method="GET"} 1.0
```

### Adapters

```bash
curl -s $API/adapters   # a list of what the next request returns
```

```bash
curl -s $API/adapters/lorascope-eeg_rest_pd
```

```json
{
  "name": "lorascope-eeg_rest_pd",
  "version": "1",
  "aliases": ["newest"],
  "registered_at": "2026-12-31T19:30:54.427000Z",
  "run_id": "4a0e8b9061574acbaefa224809f0f3f8",
  "encoder_sha": "57b0999d…",
  "encoder_repo_sha": "57091e44…",
  "modality": "eeg",
  "rank": 8,
  "alpha": 16.0,
  "total_params": 52224,
  "byte_size": 208896,
  "config_hash": "d1e4dd05…",
  "tags": {
    "adapter_name": "eeg_rest_pd-r8-a16.0-s42"
  }
}
```

```bash
curl -s "$API/adapters/lorascope-eeg_rest_pd?version=1"
curl -s "$API/adapters/lorascope-eeg_rest_pd?alias=production"
curl -s $API/adapters/lorascope-eeg_rest_pd/versions   # a list, the newest first
```

```bash
curl -s -H 'Content-Type: application/json' $API/adapters/lorascope-eeg_rest_pd/alias \
  -d '{"version": "1", "alias": "production"}'
```

```json
{
  "name": "lorascope-eeg_rest_pd",
  "version": "1",
  "aliases": ["newest", "production"],
  "…": "…"
}
```

```bash
curl -s $API/adapters/lorascope-eeg_rest_pd/runs
```

```json
[
  {
    "run_id": "4a0e8b9061574acbaefa224809f0f3f8",
    "experiment_id": "873472545245650984",
    "run_name": "eeg_rest_pd-r8-a16.0-s42",
    "status": "FINISHED",
    "start_time": "2026-12-31T19:25:08.478000Z",
    "end_time": "2026-12-31T19:30:54.445000Z",
    "metrics": {
      "final_loss": 0.6349,
      "final_step": 1000.0,
      "final_val_loss": 0.6731
    },
    "tags": {
      "dataset_id": "ds002778",
      "encoder_sha": "57b0999d…",
      "config_hash": "d1e4dd05…",
      "git_commit": "281709f8…",
      "registered_version": "1",
      "adapter_name": "eeg_rest_pd-r8-a16.0-s42",
      "adapter_bytes": "208896",
      "git_dirty": "false",
      "adapter_params": "52224"
    }
  }
]
```

### Probes

```bash
curl -s -H 'Content-Type: application/json' $API/probes/cka -d '{
  "adapter_a": {"name": "lorascope-eeg_rest_pd"},
  "condition": {"name": "eeg_rest_pd"}
}'
```

```json
{
  "adapter_a": "lorascope-eeg_rest_pd@1",
  "adapter_b": null,
  "condition": "eeg_rest_pd",
  "per_layer": {
    "block_0/attention": 0.9438,
    "block_0/mlp": 0.9973,
    "…": "…"
  },
  "matrix": [
    [0.9438, 0.0943, "…"],
    "…"
  ],
  "layer_order": ["block_0/attention", "block_0/mlp", "…"],
  "run_id": null,
  "artifacts": {
    "cka_matrix.npy": "/api/artifacts/6f86f66bebbb427abdd1d0bd941dc12b/cka_matrix.npy",
    "layer_order.json": "/api/artifacts/6f86f66bebbb427abdd1d0bd941dc12b/layer_order.json"
  }
}
```

```bash
curl -s -H 'Content-Type: application/json' $API/probes/compare -d '{
  "adapter_a": {"name": "lorascope-eeg_rest_pd"},
  "adapter_b": {"name": "lorascope-eeg_oddball", "version": "1"},
  "condition": {"name": "eeg_rest_pd"}
}'
```

```json
{
  "adapter_a": "lorascope-eeg_rest_pd@1",
  "adapter_b": "lorascope-eeg_oddball@1",
  "condition": "eeg_rest_pd",
  "metrics": {
    "cka": {
      "block_0/attention": 0.8856,
      "block_0/mlp": 0.9865,
      "…": "…"
    },
    "procrustes": {
      "block_0/attention": 0.1886,
      "block_0/mlp": 1.02,
      "…": "…"
    },
    "procrustes_relative": {
      "block_0/attention": 0.3133,
      "block_0/mlp": 0.1125,
      "…": "…"
    },
    "delta_similarity": {
      "input/patch_projection": 0.6905,
      "block_0/attention/wq": 0.2032,
      "…": "…"
    }
  },
  "artifacts": {
    "cka_matrix.npy": "/api/artifacts/02bb209b3db64bfc81fe6b0b0fcc43d1/cka_matrix.npy",
    "layer_order.json": "/api/artifacts/02bb209b3db64bfc81fe6b0b0fcc43d1/layer_order.json",
    "…": "…"
  },
  "summary": "Adapters lorascope-eeg_rest_pd@1 and lorascope-eeg_oddball@1 on condition eeg_rest_pd: most similar at block_0/mlp (CKA=0.986), most divergent at block_3/attention (CKA=0.779). The Procrustes distance is largest at block_3/attention, with 0.607 of the spread of the activations. Delta similarity ranges from 0.093 to 0.691."
}
```

```bash
curl -s -H 'Content-Type: application/json' $API/probes/run -d '{
  "adapter": {"name": "lorascope-eeg_rest_pd"},
  "condition": {"name": "eeg_rest_pd", "batch_size": 32},
  "log_to_mlflow": true
}'
```

```json
{
  "adapter": "lorascope-eeg_rest_pd@1",
  "condition": "eeg_rest_pd",
  "metrics": {
    "cka/block_0_attention": 0.9457,
    "cka/block_0_mlp": 0.9973,
    "…": "…"
  },
  "artifacts": {
    "cka_matrix.npy": "/api/artifacts/16157bf4b58d4678b847939075dfdbcf/cka_matrix.npy",
    "layer_order.json": "/api/artifacts/16157bf4b58d4678b847939075dfdbcf/layer_order.json",
    "…": "…"
  },
  "run_id": "16157bf4b58d4678b847939075dfdbcf"
}
```

```bash
curl -s -O $API/api/artifacts/02bb209b3db64bfc81fe6b0b0fcc43d1/cka_matrix.npy
```

### Runs

```bash
curl -s $API/runs/16157bf4b58d4678b847939075dfdbcf   # as in the list of an adapter's runs
```

```bash
curl -s $API/runs/16157bf4b58d4678b847939075dfdbcf/probes
```

```json
{
  "run_id": "16157bf4b58d4678b847939075dfdbcf",
  "probe_metrics": {
    "probe/cka/block_0_attention": 0.9457,
    "probe/cka/block_0_mlp": 0.9973,
    "…": "…"
  },
  "step_series": {
    "probe/cka/block_0_attention": [
      [0, 0.9457]
    ],
    "probe/cka/block_0_mlp": [
      [0, 0.9973]
    ],
    "…": "…"
  },
  "artifact_paths": ["probes/step_000000/cka_matrix.npy", "probes/step_000000/delta_spectra.npz", "…"]
}
```

```bash
curl -s $API/runs/16157bf4b58d4678b847939075dfdbcf/artifacts
```

```json
[
  {
    "run_id": "16157bf4b58d4678b847939075dfdbcf",
    "path": "probes/step_000000/cka_matrix.npy",
    "content_type": "application/x-npy",
    "size_bytes": 804,
    "download_url": "/runs/16157bf4b58d4678b847939075dfdbcf/artifacts/probes/step_000000/cka_matrix.npy"
  },
  "…"
]
```

```bash
curl -s "$API/runs/16157bf4b58d4678b847939075dfdbcf/artifacts?scope=all"
curl -s -O $API/runs/16157bf4b58d4678b847939075dfdbcf/artifacts/probes/step_000000/cka_matrix.npy
```

## Which adapter a request means

An adapter is a registered model in MLflow, such as `lorascope-eeg_rest_pd`. A request names it with a
version or with an alias, but not with both:

| Request | Result |
|---|---|
| `{"name": "…", "version": "2"}` | Exactly this version |
| `{"name": "…", "alias": "production"}` | The version that the alias points to |
| `{"name": "…"}` | The same as the alias `latest` |

**`latest` means the MLflow alias `newest`.** MLflow reserves the name `latest` for the highest version
number, which would make it impossible to promote an older version. So here, `latest` and `newest` are
the same, both when reading and when setting an alias, and responses show `newest`. If an adapter has
no alias `newest`, the request fails with 404. `GET /adapters` then shows its highest version.

To promote a version, move the alias. The API uses the new version at once. If the alias is moved
elsewhere, for example by a training run, the API notices it within 60 seconds. The weights in
memory belong to a version and not to an alias, so a moved alias never gives old weights.

Responses name the version that was used, such as `lorascope-eeg_rest_pd@1`.

## Which windows a request means

`condition` has a `name`, a `split` (`val` by default), a `batch_size` and a `seed`. The server draws
that many windows at random, and the same seed always gives the same windows. `sample_indices` names
the windows instead. An adapter can be used with every condition of its own modality.

A request can use 32 windows at most, and training used 256 for the linear probe. So the accuracies of
`/probes/run` are much rougher than those of a training run. With fewer than three windows for a
label, the linear probe is skipped, and `linear_probes_skipped.json` has the reason.

## Results

- **The CKA matrix** has the layers of `adapter_a` as rows, and those of `adapter_b` or the frozen
  encoder as columns. `per_layer` is its diagonal. It is symmetric with a diagonal of 1 only if both
  sides give the same activations, for example if an adapter is compared with itself.
- **Undefined values are left out.** The weight change of an untrained adapter is zero and has no
  direction, so `delta_similarity` is then empty.
- **Files** are in `outputs/api-artifacts/<ID>/`. The ID is that of the MLflow run, if there is one.
- **`log_to_mlflow`** keeps the result of `/probes/cka` or `/probes/run` as a run in the experiment
  `lorascope/api`. Its tags hold the adapter, the condition, the windows and the request ID. Without it,
  nothing is written to MLflow.

`/probes/run` takes the settings of [probes.md](probes.md) in `probe_config`, with these exceptions: the
windows come from `condition`, so `batch_size` has no effect. Neither have `enabled`, `every_n_steps`
and `linear_probe.max_windows`, which only matter during training. `output_dir` is refused, because a
caller must not choose where the server writes.

## Errors

Every error is JSON with the same four fields:

```json
{
  "error": "the encoder has no layers ['block_9/mlp']",
  "code": "unsupported_layer",
  "request_id": "ac70a1a0-237b-4d74-948e-1d1f1c022fb5",
  "details": {
    "valid_layers": ["input_projection", "embeddings", "block_0/attention", "…", "output"]
  }
}
```

| Status | `code` | Meaning |
|---|---|---|
| 404 | `not_found` | The adapter, condition, run or file does not exist |
| 405 | `method_not_allowed` | The path exists, but not with this method |
| 409 | `conflict` | The adapter was made for other encoder weights |
| 413 | `too_large` | The file is too large for the API |
| 422 | `validation_error` | A field is missing, unknown or has an impossible value. `details.fields` lists them |
| 422 | `unsupported_layer` | The encoder has no such layer. `details.valid_layers` lists those that it has |
| 422 | `invalid_request` | Any other request that cannot be fulfilled, such as an adapter for another modality |
| 500 | `internal_error` | A bug. The log has the details under the request ID |
| 502 | `upstream_error` | MLflow answered, but not with something usable |
| 503 | `not_ready` | MLflow, the data, the weights or enough memory is not available |

Only `/readyz` is different: with status 503, it has the same fields as with 200.

## Files of a run

`GET /runs/{run_id}/artifacts` lists the files below `probes/`, or all files with `?scope=all`. Each has
a `download_url`.

| File | Content type |
|---|---|
| `.npy` | `application/x-npy` |
| `.npz` | `application/x-npz` |
| `.json` | `application/json` |
| `.png` | `image/png` |
| `.yaml` | `application/yaml` |
| `.pkl` and unknown types | `application/octet-stream` |

Files of more than 50 MB are refused with 413. Get them from MLflow directly, for example with
`mlflow artifacts download --run-id <ID> --artifact-path <path>`.

**A `.pkl` file can run any code when it is opened.** Only open files from your own server, and with the
version of scikit-learn that they name.

## Logs and metrics

The server logs one JSON object per line to stderr. For every request, it has the time, route, method,
status, duration and request ID, but never the body or the query. A caller can send its own ID in
`X-Request-ID`: up to 128 letters, digits, dots, underscores and hyphens. Otherwise the server makes one.
Every response has the ID in the same header.

`/metrics` has the number, size and duration of the requests by route, and the memory and CPU time
of the process. `http_request_duration_seconds` is a histogram whose buckets go up to five minutes.

## How it works

| File | Contents |
|---|---|
| `settings.py` | the settings above |
| `schemas.py` | all requests and responses |
| `app.py`, `deps.py` | puts the parts together and hands them to the routes |
| `registry.py` | reads adapters, runs and files from MLflow |
| `cache.py` | encoders, adapted encoders and metadata in memory |
| `corpus.py` | reads single windows of the corpus |
| `probing.py` | resolves, computes and writes what `/probes/…` returns |
| `routes_*.py` | the endpoints |
| `errors.py`, `middleware.py` | errors, request IDs, logs and metrics |

- **Frozen encoders** are loaded when they are first needed, and then shared: there is one per modality.
  They are never modified.
- **Adapted encoders** are kept by modality, name and version. Each has its own LoRA layers, but all
  of them use the weights of the frozen encoder, which are therefore in memory only once.
- **If a cache is full,** the entry that was used longest ago is dropped.

## Limitations

- **Probes run one after another,** in the server process. A second request waits for the first, while all
  other endpoints keep answering. There is no limit on how many can wait, and no way to cancel one.
- **The first probe is slow,** because the encoder is loaded and its graphs are built. See the
  times below.
- **There are no partial results.** A response comes when everything is computed.
- **One server process only.** Each process would load its own encoders and have its own queue.
- **Changes of aliases outside the API** take up to 60 seconds.

Times on an RTX 4050 Laptop GPU, for 8 windows unless stated otherwise:

| Request | First | Repeated |
|---|--:|--:|
| `/probes/cka`, EEG | 9 to 11 s | 0.5 s |
| `/probes/compare`, EEG | 3.7 s, with one encoder already loaded | not measured |
| `/probes/run`, EEG | 3.3 s, with the encoders already loaded | 2.6 s |
| `/probes/run`, MEG | 14 s | 9 s |
| `/probes/run`, MEG, 32 windows | 43 s | not measured |

Three EEG requests to `/probes/run` at the same time took 2.7, 5.0 and 7.4 s. Meanwhile, `/version`
answered in 0.02 s and `/adapters` in 0.8 s. Layer ablation, which is off by default, takes several times
longer. The client needs a timeout that allows for that.
