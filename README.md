# LoRAscope

Mechanistic interpretability of LoRA-adapted brain foundation models, implemented natively in TensorFlow.

## Status

Phase 2 — repository scaffold complete; encoder port (Phase 3) next.

| Phase | Status |
|---|---|
| 1. Bootstrap | Done |
| 2. Repository scaffold | Done |
| 3. Encoder port | Next |
| 4–11 | Not started |

## What it will do

Nothing below is implemented yet.

- Run a brain foundation model encoder natively in TensorFlow, checked against the PyTorch reference.
- Train LoRA adapters on public brain recordings from OpenNeuro.
- Compare the encoder's representations before and after adaptation, using CKA, Procrustes analysis and probing.
- Provide the analyses through an API and serve the adapted models.

## Repository layout

```text
lorascope/
├── .github/
│   └── workflows/            CI (Phase 10)
├── configs/
│   ├── model/                encoder configs
│   ├── lora/                 LoRA rank, alpha and target configs
│   ├── data/                 dataset and preprocessing configs
│   └── probe/                mechanistic probe configs
├── data/                     datasets (not committed)
├── docs/
│   ├── architecture.md
│   └── phase-log.md
├── scripts/                  one-off helper scripts
├── src/
│   └── lorascope/
│       ├── __init__.py
│       ├── encoder/          Phase 3: TensorFlow encoder port
│       ├── data/             Phase 4: OpenNeuro and MNE pipeline
│       ├── lora/             Phase 5: Keras LoRA layers
│       ├── training/         Phase 6: training loop and MLflow
│       ├── probes/           Phase 7: CKA, Procrustes, probing
│       ├── api/              Phase 8: FastAPI analysis API
│       ├── serving/          Phase 9: TF Serving and Docker
│       └── utils/            shared helpers
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   ├── integration/
│   └── fixtures/             small golden tensors
├── weights/                  model weights (never committed)
├── .gitignore
├── .pre-commit-config.yaml
├── .python-version
├── LICENSE
├── Makefile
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

**`ref-torch`** runs the PyTorch reference and is for parity tests only:

```bash
source ~/refs/envs/ref-torch/bin/activate
```

| Command | What it does |
|---|---|
| `make lint` | Runs ruff and mypy |
| `make format` | Applies ruff fixes and formatting |
| `make test` | Runs all tests |
| `make test-gpu` | Runs the tests that need a GPU |
| `make parity` | Runs the tests against the PyTorch reference |
| `make clean` | Removes caches and build files |
| `make env-info` | Prints tool versions and GPU details |

## Licensing

- **LoRAscope's own code:** MIT. See [LICENSE](LICENSE).
- **The reference repository, [universal-brain](https://github.com/facebookresearch/universal-brain):** its code is MIT.
- **The reference model weights that LoRAscope uses:** CC BY-NC 4.0, for non-commercial use only.

LoRAscope does **not** redistribute the weights. It loads them from a local path (`~/refs/weights/`) or from your Hugging Face cache.

## Roadmap

| Phase | Scope | Branch |
|---|---|---|
| 1 | Bootstrap: reference repo, environments, checkpoint | `chore/bootstrap` |
| 2 | Repository scaffold and tooling | `chore/scaffold` |
| 3 | TensorFlow encoder port | `feat/encoder-port` |
| 4 | OpenNeuro and MNE data pipeline | `feat/data-pipeline` |
| 5 | Keras LoRA layers | `feat/lora-layers` |
| 6 | Training loop and MLflow tracking | `feat/training` |
| 7 | Probes: CKA, Procrustes, probing | `feat/probes` |
| 8 | FastAPI analysis API | `feat/analysis-api` |
| 9 | TF Serving and Docker | `feat/serving` |
| 10 | Continuous integration | `ci/workflows` |
| 11 | To be defined | To be defined |

Branch names from Phase 3 onward are provisional.
