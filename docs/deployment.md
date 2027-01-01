# Deployment

`make docker-up` starts LoRAscope as a stack of five containers on one machine: TensorFlow Serving for
fast inference, the analysis API, MLflow as the registry, and Prometheus with Grafana for metrics. It
uses free, open-source images only, and no cloud service.

> **For local development only.** Nothing in the stack has a login that protects it, so the ports are only
> open to this machine. The model weights are licensed under CC BY-NC 4.0, which forbids
> commercial use.

## Two planes

```text
                       ┌───────────────── inference plane ─────────────────┐
 signal ──────────────►│ tfserving :8501      encoder_base      (frozen)   │──► output tokens
                       │                      encoder_champion  (+ adapter)│
                       └──────────▲────────────────────────────────────────┘
                                  │ new SavedModel version, found by itself
                          make promote ◄── alias "champion" ──┐
                                                              │
                       ┌───────────────── analysis plane ─────┼────────────┐
 name of a condition ─►│ lorascope-api :8000                  │            │──► activations,
                       │   encoder and adapters in memory ◄── mlflow :5000 │    attention, probes
                       └───────────────────────────────────────────────────┘

                       ┌────────────────── observability ──────────────────┐
                       │ prometheus :9090 reads both planes ──► grafana :3000
                       └───────────────────────────────────────────────────┘
```

| | Inference plane | Analysis plane |
|---|---|---|
| Server | TensorFlow Serving | FastAPI with TensorFlow in the process |
| Input | a signal that is ready for the encoder | the name of a condition, never a signal |
| Returns | the final output | activations of any layer, attention maps, probes, runs |
| Adapters | one, baked into the model | any registered one, chosen per request |
| Change of adapter | `make promote` writes a new version | move an alias in MLflow |

**Why probes do not go through TensorFlow Serving:** a SavedModel has a fixed signature. To return
the inside of the network, it would need an output for each of the 13 probed layers and 6 attention maps,
for every adapter, and would send megabytes as JSON for each window. Ablation goes further: it changes
the network between two passes, which no signature can. The API has the encoder as Python
objects and compares two encoders where their tensors are. TensorFlow Serving, in turn, answers in
milliseconds because it does nothing but run a fixed graph. The price is that the encoder is in memory
twice.

## Start it

You need:

- Docker with Compose 2.24 or newer. In WSL2 with Docker Desktop, turn on Settings → Resources → WSL
  integration for your distribution.
- The weights in `~/refs/weights/universal-brain-xtiny-npz/encoder.npz`
  ([architecture.md](architecture.md#weight-transfer)), and the data (`make data-all`)
- The environment `dev-tf`, for the export, the promotion and the smoke test
- 9 GB of disk space for the images, or 30 GB with a GPU, and some more for the build cache

```bash
cp .env.example .env     # optional: these are the defaults
make docker-up           # or make docker-up-gpu
make docker-smoke        # checks every service and prints a summary
make docker-down         # stops everything and keeps all data
```

The first start builds two images and downloads three, which takes several minutes. It also exports the
frozen encoder to `outputs/serving/encoder_base/1`, because the released weights are not a
SavedModel. Later starts take about a minute.

| Service | Address | Image |
|---|---|---|
| Analysis API | <http://localhost:8000/docs> | `lorascope-api`, built from `deploy/Dockerfile.api` |
| TensorFlow Serving | <http://localhost:8501/v1/models/encoder_base>, gRPC on 8500 | `tensorflow/serving:2.22.0` |
| MLflow | <http://localhost:5000> | `lorascope-mlflow`, built from `deploy/Dockerfile.mlflow` |
| Prometheus | <http://localhost:9090> | `prom/prometheus:v3.17.0` |
| Grafana | <http://localhost:3000>, user `admin`, password `admin` | `grafana/grafana:13.1.13` |

| Command | What it does |
|---|---|
| `make docker-build` | Builds both images |
| `make docker-up` | Builds what changed, starts everything and waits until it is healthy |
| `make docker-up-gpu` | The same with an NVIDIA GPU for TensorFlow Serving and the API |
| `make docker-ps`, `make docker-logs` | State and logs |
| `make docker-smoke` | The smoke test. Needs no GPU |
| `make promote ADAPTER=<name>` | Serves an adapter ([below](#promote-an-adapter)) |
| `make test-e2e` | Tests the running stack, including a promotion |
| `make docker-constraints` | Writes the package versions of `dev-tf` to `deploy/constraints.txt` |
| `make docker-down` | Stops and removes the containers. Add `-v` to `docker compose down` to delete the metrics |

### With a GPU

`deploy/docker-compose.gpu.yml` uses TensorFlow Serving's GPU image and builds the API with TensorFlow's
CUDA libraries. Both share one GPU, so they only take the memory that they need. The
override also turns off TF32, which would change the outputs by about 0.01.

## Settings

All are optional, and belong in `.env`. `make docker-smoke`, `make promote` and `make test-e2e` read the
same file.

| Variable | Default | Meaning |
|---|---|---|
| `LORASCOPE_WEIGHTS_DIR` | `~/refs/weights` | Folder on this machine that holds `universal-brain-xtiny-npz/encoder.npz` |
| `BIND_ADDRESS` | `127.0.0.1` | Who can reach the ports. `0.0.0.0` opens them to the network, without any login |
| `API_PORT` | `8000` | Analysis API |
| `TFSERVING_REST_PORT`, `TFSERVING_GRPC_PORT` | `8501`, `8500` | TensorFlow Serving |
| `MLFLOW_PORT` | `5000` | MLflow |
| `PROMETHEUS_PORT`, `GRAFANA_PORT` | `9090`, `3000` | Metrics |
| `COMPOSE_PROJECT_NAME` | `lorascope` | Prefix of the containers and volumes |

`~/refs/weights.meta.txt` says which model and revision the weights folder holds. The Makefile sets
`GIT_SHA`, `GIT_DIRTY` and `ENCODER_REPO_SHA`, which the API reports under `/version`, and
`HOST_UID` and `HOST_GID`, so that files in `outputs/` belong to you.

If a port is taken, `docker compose` says so. Change it in `.env`.

## What is mounted, and the licence of the weights

**No image contains weights, recordings or adapters.** The weights are CC BY-NC 4.0 and LoRAscope's
code is MIT. An image with both could not be passed on under the MIT licence. So the images hold code
only, and could be published; the weights stay in a folder that containers read.

`.dockerignore` refuses everything that it does not list, so a stray `COPY` cannot include weights
either.

| On this machine | In the container | Access |
|---|---|---|
| `~/refs/weights` | `lorascope-api:/weights` | read |
| `data/` | `lorascope-api:/data` | read |
| `outputs/serving/` | `tfserving:/models` | read |
| `mlruns/` | `mlflow:/import` | read, at the first start |
| `outputs/mlflow/` | `mlflow:/mlflow` | write: database and artifacts |
| `outputs/` | `lorascope-api:/outputs` | write: probe results and downloaded adapters |
| volumes `prom-data`, `grafana-data` | Prometheus and Grafana | write |

> **The SavedModels in `outputs/serving/` contain the encoder's weights,** and so fall under CC BY-NC 4.0
> too. Git ignores that folder. Do not publish it.

## TensorFlow Serving

| Model | Folder | Contents |
|---|---|---|
| `encoder_base` | `outputs/serving/encoder_base/1` | the frozen encoder, for EEG |
| `encoder_champion` | `outputs/serving/encoder_champion/<version>` | the encoder with the promoted adapter |

`encoder_champion` does not exist before the first promotion. The server starts without it, and adds
it when its first version appears.

Each model is for one modality. To export the frozen encoder for another one, delete
`outputs/serving/encoder_base` and run `make docker-prepare MODALITY=meg`. A promoted adapter brings its
own modality.

```python
from lorascope.serving.client import TFServingClient

with TFServingClient("http://localhost:8501") as serving:
    tokens = serving.predict(
        "encoder_champion",
        {"inputs": signal, "channel_positions": positions},  # (batch, channels, samples), (…, 3)
    )
```

- **Inputs:** `inputs` is the signal, and `channel_positions` the sensor positions, which every modality but
  fMRI needs. `metadata.json` in each version's folder lists the shapes, the sampling rate, and the
  adapter.
- **Ready for the encoder** means filtered and scaled as in
  [architecture.md](architecture.md#expected-inputs). `Encoder.prepare` turns the arrays of the corpus into
  these inputs.
- **Format:** `{"inputs": {"inputs": [...], "channel_positions": [...]}}`, answered by
  `{"outputs": [...]}`. That is the column format of the REST API. The row format (`instances`) also
  works, but repeats the names for each window.
- **A signal of zeros** gives an output of zeros, because the encoder ignores silent channels. It is no
  use as a test.

## Promote an adapter

The alias `champion` in MLflow decides which version of an adapter is served:

```bash
make promote ADAPTER=lorascope-eeg_rest_pd VERSION=1   # point champion to version 1, and serve it
make promote ADAPTER=lorascope-eeg_rest_pd             # serve the version that champion points to
```

1. `lorascope.serving.promote` looks up the alias.
2. It bakes the adapter into the encoder and writes a SavedModel to a temporary folder. Then it
   renames that folder to the next version, so TensorFlow Serving never sees half a model.
3. TensorFlow Serving finds the folder, loads it, switches to it and drops the old version. It keeps
   answering meanwhile.
4. A line in `outputs/promotions.jsonl` records the time, adapter, alias, version and encoder.

**Nothing restarts.** Two settings of TensorFlow Serving are responsible:

| Setting | Finds | Measured |
|---|---|--:|
| `--file_system_poll_wait_seconds=1` | a new version of a known model, so every later promotion | up to 3 s |
| `--model_config_file_poll_wait_seconds=10` | a new model in the configuration, so the first promotion | up to 11 s |

- **Promoting twice** changes nothing the second time. The command says "already promoted" and succeeds.
- **To go back,** promote the earlier adapter again. It gets a new version number, because TensorFlow
  Serving always serves the highest one.
- **Moving the alias in MLflow alone** does not change what is served. Run `make promote` afterwards.
- **Each adapter has its own `champion`.** The one that was promoted last is served.
- **The registry** is the MLflow server of the stack, unless `LORASCOPE_TRACKING_URI` names another one.
- **Old versions stay on the disk,** at 8 MB each for EEG. You can delete all but the highest number.

## MLflow in the stack

The server keeps its database and artifacts in `outputs/mlflow/`. At the first start it copies everything
from `./mlruns`, where `make train` logs by default. It never changes `./mlruns`.

> **Runs that are logged to `./mlruns` later are not in the stack.** Once you use the stack, send new
> runs to it:
>
> ```bash
> make train CONDITION=eeg_rest_pd ARGS="tracking.tracking_uri=http://localhost:5000"
> ```

To copy `./mlruns` again, stop the stack and delete `outputs/mlflow/`. That also deletes the runs and
aliases that only exist in the stack.

## Health

| Service | Check | Meaning |
|---|---|---|
| API | `/healthz` | the process answers |
| API | `/readyz` | MLflow answers, the data manifest is valid, and the weights file is there. Otherwise 503 with the reason |
| TensorFlow Serving | `/v1/models/encoder_base` | the frozen encoder is loaded |
| MLflow | `/health` | the server answers |
| Prometheus | `/-/ready` | it accepts queries |
| Grafana | `/api/health` | it answers, and its database works |

Compose starts the API when MLflow and TensorFlow Serving are healthy. Its own check uses `/healthz`, so
that a missing file is reported by `/readyz` and does not stop the container.

`make docker-smoke` goes further. It compares both served models with the encoder in a Python process, on a
real window, and fails if a value differs by more than 1e-4. So far the difference was exactly 0 on the CPU.

## Metrics

| Service | Path | Important metrics |
|---|---|---|
| API | `/metrics` | `http_requests_total`, `http_request_duration_seconds` by `handler`, `method` and `status` |
| TensorFlow Serving | `/monitoring/prometheus/metrics` | `:tensorflow:serving:request_count`, and `:tensorflow:serving:request_latency` in microseconds |
| Prometheus | `/metrics` | its own |

Prometheus reads them every 15 seconds. Grafana gets its data source and the dashboard **LoRAscope** from
`deploy/grafana/`. It has seven panels: reachable targets, request rates and 95th percentiles of the
durations of both planes, and success rate and throughput of the probes. Edit
`deploy/grafana/dashboards/lorascope.json`, which Grafana reads every 30 seconds. Changes in the browser cannot
be saved.

- **Rates need two measurements,** so panels stay empty for the first half minute, and the latency panels as
  long as nobody sends requests.
- **Health checks count as requests,** both in the API (`/healthz`) and in TensorFlow Serving
  (`encoder_base`, one every ten seconds). The latency panel of TensorFlow Serving shows predictions only.

## Limitations

- **The encoder is in memory twice,** once per plane.
- **TensorFlow Serving returns final outputs only.** Everything else comes from the API.
- **The first request for a new version is slow,** up to a few seconds, because TensorFlow optimizes
  the graph then. There are no warm-up requests.
- **MLflow uses SQLite** and one worker. That is fine for one person, and no basis for high
  availability.
- **There is no login** in front of any service, and Grafana's password is public. For local
  development only.
- **The weights may not be used commercially** (CC BY-NC 4.0). That includes every SavedModel and adapted
  encoder.
- **Package versions in the images** are those of `deploy/constraints.txt`. After a change of `dev-tf`, run
  `make docker-constraints`.
