# LoRAscope

Mechanistic interpretability of LoRA-adapted brain foundation models, implemented natively in TensorFlow.

## Status

Phase 8 — analysis API complete; serving (Phase 9) next.

| Phase | Status |
|---|---|
| 1. Bootstrap | Done |
| 2. Repository scaffold | Done |
| 3. Encoder port | Done |
| 4. Data pipeline | Done |
| 5. LoRA layers | Done |
| 6. Training | Done |
| 7. Probes | Done |
| 8. Analysis API | Done |
| 9. Serving | Next |
| 10–11 | Not started |

## What it does

- Runs the Universal Brain XTiny encoder natively in TensorFlow, for EEG, MEG, iEEG, fNIRS and fMRI. Its outputs match the PyTorch reference to within 1e-4 on CPU and GPU. See [docs/architecture.md](docs/architecture.md).
- Turns five public OpenNeuro datasets (EEG, MEG, iEEG and fNIRS) into tensors for the encoder, with a DVC pipeline. See [docs/data.md](docs/data.md).
- Trains a LoRA adapter for each dataset by masked reconstruction, and records the runs and adapters with MLflow. See [docs/lora.md](docs/lora.md) and [docs/training.md](docs/training.md).
- Measures what each adapter changes inside the encoder, with CKA, Procrustes analysis, attention divergence, linear probes, weight analysis and layer ablation. See [docs/probes.md](docs/probes.md).
- Provides the adapters, probes and results through an HTTP API, which reads recordings only from its own corpus. See [docs/api.md](docs/api.md).

Planned:

- Serve the adapted models.

## Repository layout

```text
lorascope/
├── .github/
│   └── workflows/            CI (Phase 10)
├── configs/
│   ├── model/                encoder configs
│   ├── lora/                 LoRA rank, alpha and target configs
│   ├── data/                 dataset and preprocessing configs
│   └── train/                training and probe configs
├── data/                     datasets (not committed; tracked by DVC)
├── docs/
│   ├── api.md
│   ├── architecture.md
│   ├── data.md
│   ├── lora.md
│   ├── phase-log.md
│   ├── probes.md
│   └── training.md
├── scripts/
│   └── reference/            weight dump, fixtures and ONNX export (ref-torch)
├── src/
│   └── lorascope/
│       ├── __init__.py
│       ├── encoder/          Phase 3: TensorFlow encoder port
│       ├── data/             Phase 4: OpenNeuro and MNE pipeline
│       ├── lora/             Phase 5: Keras LoRA layers
│       ├── training/         Phase 6: training loop and MLflow
│       ├── probes/           Phase 7: comparisons of both encoders
│       ├── api/              Phase 8: FastAPI analysis API
│       ├── serving/          Phase 9: TF Serving and Docker
│       └── utils/            shared helpers
├── tests/
│   ├── __init__.py
│   ├── api_tools.py
│   ├── conftest.py
│   ├── data_tools.py
│   ├── parity_tools.py
│   ├── small_encoder.py
│   ├── training_tools.py
│   ├── unit/
│   ├── integration/
│   └── fixtures/             small golden tensors
├── weights/                  model weights (never committed)
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version
├── LICENSE
├── Makefile
├── dvc.lock                  hashes of all data files
├── dvc.yaml                  stages of the data pipeline
├── pyproject.toml
└── README.md
```

## Environment setup

Development happens on Linux (here, Ubuntu in WSL2) with Python 3.12 and `uv`. There are two separate environments. Never install PyTorch and TensorFlow into the same one.

**`dev-tf`** is for all LoRAscope work:

```bash
source ~/refs/envs/dev-tf/bin/activate
uv pip install -e ".[dev]"
pre-commit install
make env-info
```

Keep `dev-tf` active when you commit, because the mypy hook uses it.

**`ref-torch`** runs the PyTorch reference. It is needed to convert the weights, once, and to regenerate the test fixtures:

```bash
source ~/refs/envs/ref-torch/bin/activate
python scripts/reference/dump_weights.py   # writes encoder.npz to ~/refs/weights/
python scripts/reference/make_fixtures.py  # only if the fixtures must change
```

The tests look for the converted weights in `~/refs/weights/universal-brain-xtiny-npz/encoder.npz`. Set `LORASCOPE_WEIGHTS` to use another file.

| Command | What it does |
|---|---|
| `make lint` | Runs ruff and mypy |
| `make format` | Applies ruff fixes and formatting |
| `make test` | Runs the fast unit tests on the CPU |
| `make test-all` | Runs all tests, and skips those whose weights, data or GPU are missing |
| `make test-gpu` | Runs the tests that need a GPU, and fails without one |
| `make parity` | Compares the encoder with the PyTorch reference and prints a table; fails without the weights |
| `make data-all` | Downloads and processes all datasets, where out of date |
| `make data-check` | Validates the data manifest and every tensor file |
| `make config-check CONDITION=<name>` | Prints the resolved training settings of a condition |
| `make train CONDITION=<name>` | Trains an adapter on the GPU |
| `make train-smoke` | Trains for 20 steps, to check that everything works |
| `make probe CONDITION=<name>` | Compares the encoder with and without the newest adapter of a condition |
| `make api` | Starts the analysis API on port 8000 |
| `make openapi` | Writes the description of the API to `outputs/openapi.json` |
| `make clean` | Removes caches and build files |
| `make env-info` | Prints tool versions and GPU details |

## Licensing

- **LoRAscope's own code:** MIT. See [LICENSE](LICENSE).
- **The reference repository, [universal-brain](https://github.com/facebookresearch/universal-brain):** its code is MIT.
- **The reference model weights that LoRAscope uses:** CC BY-NC 4.0, for non-commercial use only.
- **The datasets that LoRAscope uses:** CC0. See [docs/data.md](docs/data.md#licences).

LoRAscope does **not** redistribute the weights or the datasets. It loads the weights from a local path (`~/refs/weights/`) or from your Hugging Face cache.

## Roadmap

| Phase | Scope | Branch |
|---|---|---|
| 1 | Bootstrap: reference repo, environments, checkpoint | `chore/bootstrap` |
| 2 | Repository scaffold and tooling | `chore/scaffold` |
| 3 | TensorFlow encoder port | `feat/tf-encoder-port` |
| 4 | OpenNeuro and MNE data pipeline | `feat/data-pipeline` |
| 5 | Keras LoRA layers | `feat/lora-layers` |
| 6 | Training loop and MLflow tracking | `feat/experiment-tracking` |
| 7 | Probes: CKA, Procrustes, attention, linear probes, ablation | `feat/mechanistic-probes` |
| 8 | FastAPI analysis API | `feat/serving-api` |
| 9 | TF Serving and Docker | `feat/serving` |
| 10 | Continuous integration | `ci/workflows` |
| 11 | To be defined | To be defined |

Branch names from Phase 9 onward are provisional.
