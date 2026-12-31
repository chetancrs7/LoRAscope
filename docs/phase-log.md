# Phase log

## Phase 2: repository scaffold (2026-12-31)

Branch: `chore/scaffold`

Created:

- Package skeleton in `src/lorascope/`, with one empty directory for each later phase
- Empty `configs/`, `data/`, `scripts/`, `tests/` and `weights/` directories
- `pyproject.toml` with dependencies and the ruff, mypy and pytest settings
- `.pre-commit-config.yaml`, `Makefile`, `.gitignore`, `.python-version` and `LICENSE`
- `README.md` and a stub of `docs/architecture.md`

Decisions:

- **Build backend:** hatchling, because it handles the src layout with little configuration
  and writes no `*.egg-info` into the source tree.
- **ONNX Runtime:** the GPU build on Linux x86-64 and the CPU build elsewhere. Both install
  the same Python package, so having both would break GPU support.
- **Ignore rules:** `/data/*` and `/weights/*` are tied to the top level, so
  `src/lorascope/data/` and `configs/data/` stay tracked.
- **Empty test runs:** `make test`, `make test-gpu` and `make parity` accept pytest's "no
  tests collected" exit code for now. Remove that exception when the first tests are added.

Note for later phases:

- Call `onnxruntime.preload_dlls()` before creating an ONNX Runtime session. Without it, the
  CUDA libraries installed in `dev-tf` are not found and the session falls back to CPU.

No encoder, LoRA, data, probe, API or serving code was written.
