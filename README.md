# LoRAscope

Mechanistic interpretability of LoRA-adapted brain foundation models, implemented natively in TensorFlow.

[![ci](https://github.com/chetancrs7/LoRAscope/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/chetancrs7/LoRAscope/actions/workflows/ci.yml)

Brain foundation models are encoders that were trained on many recordings of brain activity. LoRA adapts such a model to
new data by training small matrices next to its frozen layers, but the training loss does not say what these matrices
change inside the network. LoRAscope is a toolkit for that question: it prepares public recordings, trains adapters,
compares the frozen and the adapted encoder layer by layer, and provides the results through an API and a local
Docker stack.

## What's in the box

- **Encoder:** a TensorFlow port of [Universal Brain](https://github.com/facebookresearch/universal-brain) XTiny for EEG, MEG,
  iEEG, fNIRS and fMRI. Its outputs match PyTorch within 1e-4 on the CPU and the GPU.[^parity]
- **Data:** a DVC pipeline that turns five OpenNeuro datasets, of four modalities, into tensors for the encoder.[^data]
- **LoRA:** Keras layers written from scratch. A new adapter does not change the encoder's output by a single
  bit,[^zero] and a registry keeps trained ones.
- **Training:** masked reconstruction, configured with Hydra and recorded with MLflow, whose Model Registry finds
  adapters by alias.
- **Probes:** CKA, Procrustes distance, attention divergence, linear probes, weight deltas and layer ablation. The first five
  run during training by default, and log to the same MLflow run.[^probes]
- **Analysis API:** FastAPI with typed requests and responses and an OpenAPI schema. It never accepts recordings.[^api]
- **Deployment:** TensorFlow Serving, the API, MLflow, Prometheus and Grafana in one Docker Compose file.
- **CI:** lint, type checks, unit tests and image builds on GitHub Actions. It has no GPU and no weights, so
  it [cannot check everything](docs/ci.md#what-ci-cannot-verify).

## Architecture at a glance

```text
analysis plane    condition name ───► lorascope-api ───► activations, attention maps, probes
                                           ▲ adapters, by name and alias
registry          make train ───► mlflow ──┴──► make promote ──┐ SavedModel with the adapter
                                                               ▼
inference plane   signal ───► tfserving: encoder_base, encoder_champion ───► output tokens
```

A served model is a fixed graph and only returns final outputs. Looking inside the network needs the encoder as Python
objects, so the API has its own copy. [docs/architecture.md](docs/architecture.md) has the full diagram and a guide to
all other documents.

## Quickstart

You need Docker with Compose, [a Python environment](CONTRIBUTING.md#set-up) with LoRAscope, and
[the converted weights](docs/reproduction.md#the-weights) in `~/refs/weights`. [The data](docs/reproduction.md#the-data) must be in the
clone before the last command: `make data-all` puts it there. On a new machine, these preparations take longer than the demo.

```bash
git clone https://github.com/chetancrs7/LoRAscope.git lorascope && cd lorascope
cp .env.example .env    # edit it if the weights are not in ~/refs/weights, or a port is taken
make demo
```

The demo needs no GPU. It starts the stack, trains an adapter on the smallest condition for 100 steps, serves it, and asks the
API what it changed. On a laptop, that took 10 minutes: 4 to build the images and start the stack, 5 for the training, and 1 for
the rest.[^demo] The first time takes longer, because Docker also has to download images and packages.

| Result of the demo[^demo] | |
|---|---|
| Validation loss, before and after training | 1.8720 and 1.5757 |
| CKA between the frozen and the adapted encoder, final output | 0.9893 |
| Layer with the lowest CKA | attention of block 3: 0.9587 |

These numbers show that every part works. A run of 100 steps on three people is not a finding about the brain.

The stack keeps running afterwards. `make docker-down` stops it, and `DEMO_TEARDOWN=1 make demo` stops it by itself. To
work without Docker, see [docs/reproduction.md](docs/reproduction.md#without-docker).

## Reproducing a specific MLflow run

Each run records its Git commit, its settings, and a hash of them. This repeats the training of the demo, run
`c0b11eba52fa4daa8367e45d636cd208`, without Docker:

```bash
git checkout c5bb9b596e4fff1945dab12eebe3e54cc25bf86e
make data-all    # or dvc pull, on a machine with the DVC remote
python -m lorascope.training.train -c configs/train/eeg_rest_pd.yaml --cpu condition=eeg_rest_pd \
  max_steps=100 tracking.register_name=lorascope-demo
```

It should print the same `config_hash`, and the same validation loss within a small tolerance.
[docs/reproduction.md](docs/reproduction.md) has the tolerance, the expected values of all runs, and a checklist.

## Repository layout

```text
lorascope/
├── .github/               CI, Dependabot, templates for issues and pull requests
├── configs/
│   ├── data/              dataset, people and preprocessing of each condition
│   ├── lora/              rank, scaling and targets of the adapters
│   └── train/             training and probes
├── data/                  datasets, tracked by DVC and not in Git
├── deploy/                Docker Compose, images, Prometheus, Grafana
├── docs/                  see the reading guide in docs/architecture.md
├── scripts/
│   ├── demo.sh            the demo
│   ├── smoke_test.sh      checks the running stack
│   └── reference/         converts the PyTorch weights, makes the fixtures
├── src/lorascope/         encoder, data, lora, training, probes, api, serving
├── tests/
│   ├── fixtures/          golden outputs of the PyTorch reference
│   ├── integration/       tests that need weights, data, a GPU or the stack
│   └── unit/              tests that run anywhere
├── Makefile               every command; CONTRIBUTING.md explains the common ones
└── dvc.yaml               the stages of the data pipeline
```

## Licensing

- **LoRAscope's code:** MIT. See [LICENSE](LICENSE).
- **The reference repository, [universal-brain](https://github.com/facebookresearch/universal-brain):** its code is MIT.
- **The model weights that LoRAscope uses:** CC BY-NC 4.0. They are **not** redistributed here. You download
  them yourself, and the stack mounts them from a local folder.
- **The datasets:** CC0. They are not redistributed either. See [docs/data.md](docs/data.md#licences).

Together this means: **research and non-commercial use only.** No Docker image contains weights, but the SavedModels that
you export do. [docs/deployment.md](docs/deployment.md#what-is-mounted-and-the-licence-of-the-weights) has the details.

## Status

v0.1.0 — research infrastructure; non-commercial weights; not production-ready.

- **Little data:** five people and one adapter per condition, with one seed.
- **No fMRI condition,** although the encoder supports fMRI.
- **The trained adapters and MLflow runs are not published.** They have to be trained again.
- **Local only:** nothing in the stack has a login that protects it.
- **No comparison with published results.**

[docs/limitations.md](docs/limitations.md) explains these points and lists ideas for a next version.
[CHANGELOG.md](CHANGELOG.md) lists what exists, and [CONTRIBUTING.md](CONTRIBUTING.md) says how to help.

## Citation

```bibtex
@software{lorascope,
  author  = {{LoRAscope contributors}},
  title   = {LoRAscope},
  year    = {2027},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/chetancrs7/LoRAscope}
}
```

The same as [CITATION.cff](CITATION.cff). Please also cite Universal Brain and the datasets that you use. The authors of two
datasets [ask for something specific](docs/data.md#licences).

## Acknowledgements

- **[universal-brain](https://github.com/facebookresearch/universal-brain)** by Meta: the model, its weights and the reference code
- **OpenNeuro** and the people who shared [ds002778](https://openneuro.org/datasets/ds002778),
  [ds003061](https://openneuro.org/datasets/ds003061), [ds004194](https://openneuro.org/datasets/ds004194),
  [ds006502](https://openneuro.org/datasets/ds006502) and [ds008544](https://openneuro.org/datasets/ds008544)
- **Open-source tools:** TensorFlow, TensorFlow Serving, Keras, MLflow, DVC, Hydra, FastAPI, Pydantic, MNE, scikit-learn,
  Prometheus and Grafana

[^parity]: `tests/integration/test_encoder_parity.py`, run with `make parity`. It needs the weights. The measured differences
    are in [docs/architecture.md](docs/architecture.md#parity-with-pytorch).
[^data]: `configs/data/` and `dvc.yaml`, checked with `make data-check`.
[^zero]: `tests/unit/test_lora_invariants.py` for a layer, `tests/integration/test_lora_integration.py` for the encoder.
[^probes]: `tests/unit/test_probe_runner.py` and `configs/train/base.yaml`. Layer ablation is off by default, because it
    takes several times longer.
[^api]: `tests/unit/test_api_schemas.py`: requests refuse unknown fields.
[^demo]: MLflow run `c0b11eba52fa4daa8367e45d636cd208` on the CPU of a laptop (AMD Ryzen 7 7735HS). `scripts/demo.sh` makes
    it, and [docs/reproduction.md](docs/reproduction.md#expected-values) lists its values.
