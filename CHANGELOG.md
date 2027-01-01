# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning: [SemVer](https://semver.org/).

## [0.1.0] - 2027-01-01

The first release. [docs/phase-log.md](docs/phase-log.md) records how each part came about.

### Added

- **Encoder:** a TensorFlow port of Universal Brain XTiny for EEG, MEG, iEEG, fNIRS and fMRI, with golden
  fixtures and a parity suite against the PyTorch reference.
- **Data pipeline:** five conditions from OpenNeuro (two EEG, one MEG, one iEEG, one fNIRS) as tensors for the
  encoder, tracked by DVC and split by person.
- **LoRA:** Keras layers written from scratch, which leave the encoder's output unchanged at first, and a registry
  for adapters.
- **Training:** masked reconstruction with settings from Hydra, MLflow runs, resumable checkpoints, and adapters in the
  MLflow Model Registry under aliases.
- **Probes:** CKA, Procrustes distance, attention divergence, linear probes, weight deltas and layer ablation, during
  training and as a command.
- **Analysis API:** FastAPI endpoints for adapters, probes and runs, which never accept recordings.
- **Deployment:** TensorFlow Serving, the API, MLflow, Prometheus and Grafana in one Docker Compose stack, and
  `make promote`, which changes the served adapter without a restart.
- **Continuous integration:** lint, type checks, unit tests, image builds and the SavedModel export on GitHub
  Actions, and GPU parity tests on request.
- **Demo and guides:** `make demo`, [docs/reproduction.md](docs/reproduction.md) and
  [docs/limitations.md](docs/limitations.md).

### Notes

- Weights from the reference model are CC BY-NC 4.0 (non-commercial); LoRAscope does not redistribute them.
- Trained adapters and MLflow runs are not part of the release. [docs/reproduction.md](docs/reproduction.md)
  describes how to make them again.

[0.1.0]: https://github.com/chetancrs7/LoRAscope/releases/tag/v0.1.0
