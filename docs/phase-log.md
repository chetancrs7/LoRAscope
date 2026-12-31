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

## Phase 3: TensorFlow encoder port (2026-12-31)

Branch: `feat/tf-encoder-port`

Created:

- `src/lorascope/encoder/`: the encoder for all five modalities, its weight loading and the
  `Encoder` class
- `scripts/reference/`: scripts for `ref-torch` that dump the weights, make the fixtures and
  export ONNX files
- `tests/fixtures/`: 21 golden fixtures (35 MB) and `manifest.json`
- Tests of parity, weight transfer and the interface

Result: every fixture is within the agreed limits on CPU and GPU, and no limit was relaxed.
The numbers are in [architecture.md](architecture.md).

Decisions:

- **Manual port:** it reached parity, so neither onnx2tf nor ONNX Runtime is used.
- **Golden values from the CPU:** on CUDA the reference computes attention in bfloat16, which
  is too coarse to test against. The Phase 1 smoke test therefore uses `output_cpu_fp32`.
- **TF32 off:** creating an `Encoder` turns it off for the whole process.
- **No float16:** the reference does not support it.
- **Smaller fixtures:** long sequences store activations for a subset of tokens.
- **Weights stay outside Git:** the parity tests need `encoder.npz`. A machine without it, such
  as a CI runner, can only run the interface tests.

Notes for later phases:

- **Atlas files:** building the iEEG and fMRI input layers in PyTorch downloads about 760 MB to
  `~/refs/atlases/`. TemplateFlow replaced two of the files on 2026-12-11, so the reference's
  checksum test now rejects the current versions. The versions from 2026-12-01 are still on
  the server and pass it. They are already in place on this machine.
- **ONNX exports:** the files in `~/refs/onnx/` have fixed input shapes.
