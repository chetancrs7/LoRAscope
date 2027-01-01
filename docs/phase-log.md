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

## Phase 4: data pipeline (2026-12-31)

Branch: `feat/data-pipeline`

Created:

- `src/lorascope/data/`: download, preprocessing, splits, tensors and the manifest
- `configs/data/`: the settings of five conditions
- `dvc.yaml` and `dvc.lock`: 5 stages, 4 of them once per condition, so 21 in total
- Tests of shapes, leakage, determinism and the manifest, and of the encoder on every
  condition
- `docs/data.md`

| Condition | Dataset | People | Windows | Raw | Processed |
|---|---|--:|--:|--:|--:|
| `eeg_oddball` | ds003061 1.1.2 | 5 | 11,137 | 948 MB | 526 MB |
| `eeg_rest_pd` | ds002778 1.0.5 | 5 | 241 | 124 MB | 46 MB |
| `fnirs_walking` | ds008544 1.0.0 | 5 | 496 | 425 MB | 56 MB |
| `ieeg_visual` | ds004194 3.0.0 | 5 | 648 | 424 MB | 121 MB |
| `meg_motor_skill` | ds006502 1.0.0 | 5 | 374 | 2,241 MB | 604 MB |
| Total | | 25 | 12,896 | 4,162 MB | 1,353 MB |

The interim files take another 1,481 MB. No condition failed.

Decisions:

- **Same preprocessing as in pretraining:** with matching settings, the signals equal those of
  the reference's own processor exactly. `docs/data.md` lists the chosen differences.
- **Splits before tensors:** one file is written per split, so the split must come first.
  Split files are in `data/splits/`, because DVC does not allow one stage's output inside
  another's.
- **`data/` is not in `.dvcignore`:** DVC refuses outputs that it is told to ignore. Git
  ignores the folder.
- **Dropped candidates:** datasets that the encoder was pretrained on, fMRI, which MNE cannot
  read, and datasets with inconsistent channel names or flat sensor maps.

Problems found in the datasets:

- **ds002778:** the recordings of pd6 and pd16 on medication are already filtered. Neither
  person is used.
- **ds004194, ds006502:** the names in the recordings and in `channels.tsv` differ in spelling,
  but not in order. The setting `rename_channels` allows this.
- **ds006502:** mne-bids marks eye-tracker channels in a way that MNE cannot handle, so they
  are dropped first.
- **ds008544:** the sensor positions are in another frame than MNE expects. The landmarks in
  the files correct this.

Notes for later phases:

- **Validation and test sets are one person each.** Consider cross-validation over people
  before drawing conclusions from the scores.
- **MEG windows are long:** 272 sensors for 8 s give 4,352 tokens per window, against 128 to
  1,520 for the other conditions.

## Phase 5: LoRA layers (2026-12-31)

Branch: `feat/lora-layers`

Created:

- `src/lorascope/lora/`: the settings, the layer, injection and the adapter registry
- `configs/lora/`: a default and one file per condition
- Property-based tests of the layer, unit tests of injection and adapters, and integration
  tests on the released weights with real recordings
- `docs/lora.md`

Result: with a new adapter, the output equals the frozen encoder's exactly for all five
conditions, on the GPU. A saved and reloaded adapter gives the same output exactly.

**Not met: "LoRA adds less than 1% of the parameters".** Rank 8 on the attention layers adds
49,152. That is 0.11% of the published encoder, but 2.6% to 3.1% of the part that one modality
uses, except for fMRI. The rank stays at 8, as specified. Rank 2 would be below 1%.

Changes to the Phase 3 encoder:

- **`lora_targets()` also lists `input/patch_projection`.** The condition configs target it, and
  targets must come from this method. After injection it lists only the wrapped layers.
- **`Encoder.copy()` is new.** Injection needs it to leave the original unmodified.

Decisions:

- **Built from scratch:** neither PEFT nor loralib is used.
- **No convolutional LoRA layer:** the patch projection ends in a `Dense` layer, which is the
  part that is adapted.
- **Extra fields in `adapter.json`:** the modality and the model revision, so that an adapter
  cannot be applied to an encoder it does not fit.
- **Test helpers:** the small random encoder moved to `tests/small_encoder.py`, because two test
  files use it now.

Notes for later phases:

- **Dropout needs a training mode.** The methods of `Encoder` always run in inference mode, so
  the dropout of 0.1 in the condition configs has no effect through them. Phase 6 has to add a
  `training` argument or call `encoder.model(inputs, training=True)`.
- **Use `encoder.model.trainable_variables` for gradients.** `tape.watched_variables()` also
  lists the frozen weights.

## Phase 6: adapter training (2026-12-31)

Branch: `feat/experiment-tracking`

Created:

- `src/lorascope/training/`: settings, objective, trainer, callbacks, MLflow tracking, the
  adapter's MLflow format, and the command
- `configs/train/`: a base, one file per condition, and `smoke.yaml`
- `make config-check`, `make train`, `make train-smoke` and `make test-all`
- Tests of the settings, the masks, the training loop, repeated runs, resuming and the registry
- `docs/training.md`

Result: one adapter per condition is trained and registered as version 1. The validation losses end
at 0.31 to 0.67, and all are well below those of a mean guess (0.71 to 1.31). The table is in
[training.md](training.md#results). Two smoke runs with one seed give identical metrics on the GPU, and so
does a run that is interrupted and resumed.

Changes to earlier phases:

- **`Encoder.prepare` is public** (it was `_prepare`). Training needs the encoder's input checks,
  but has to call the Keras model itself.
- **`make test` runs only the fast unit tests on the CPU.** `make test-all` runs everything.

Decisions that differ from the plan:

- **The alias is `newest`,** because MLflow reserves `latest`.
- **The file store needs `MLFLOW_ALLOW_FILE_STORE`** in MLflow 3.19. The code sets it for
  `file:` addresses. SQLite works too.
- **Hidden patches become zeros.** A learned mask token would be a trainable weight outside the
  LoRA matrices.
- **Hydra cannot choose files by `${condition}`.** `load_config` turns `condition=<name>` into the
  choice of the data file.
- **`make config-check` runs `lorascope.training.config`.** `OmegaConf.to_yaml` cannot print the
  checked settings, which are a Pydantic object.
- **The MLflow format has no pickled code,** and its `predict` raises `NotImplementedError`.
- **Smoke runs have their own experiment and model name,** so they never replace a trained adapter.
- **MLflow's usage reports are turned off.**

Notes for later phases:

- **Validation has a single subject per condition.** A lower loss on it is weak evidence of a better adapter.
- **The number of steps is a guess.** All losses are flat at the end, but the learning rate falls to
  zero there, so longer runs might still help.
- **The adapters are only on the machine that trained them,** in `mlruns/` and `outputs/`. Git
  ignores both folders.
- **The auxiliary head stays near chance on `eeg_rest_pd`** (accuracy 0.52, AUC 0.63 on 46
  windows of one subject). Phase 7 should not expect the labels to be easy to read.
- **Probes are callbacks.** They can use the frozen and the adapted encoder of the trainer.

## Phase 7: mechanistic probes (2027-01-01)

Branch: `feat/mechanistic-probes`, which starts from `feat/experiment-tracking`

Created:

- `src/lorascope/probes/`: six probes, their settings, `ProbeRunner` and the command
- `MechanisticProbeCallback`, which replaces the placeholder `Phase7ProbeSlot`
- The section `probes` in `configs/train/base.yaml`, and `make probe`
- Tests of each probe against SciPy, NumPy or cases with known answers, and of a training run with
  probes
- `docs/probes.md`

Result: all five trained adapters are probed. The tables are in
[probes.md](probes.md#results-on-the-trained-adapters).

Changes to earlier phases:

- **`probe_slots` is now `probes`,** a section with settings. `config_hash` ignores it, so the hashes
  of the adapters from Phase 6 stay valid.
- **Callbacks get their `trainer` in `train()`,** not in `prepare()`, because the probes need the
  adapted encoder that `prepare()` creates.
- **`configs/probe/` is gone.** The settings are in `configs/train/base.yaml`.

Decisions that differ from the plan:

- **The callback is not a Keras callback.** The training loop is not `model.fit`, so it uses the
  project's own `Callback` with `on_step_end`.
- **The last step is always probed,** also if it is not a multiple of `every_n_steps`.
- **The linear probe has its own number of windows** (`max_windows`, 256). Eight windows are too few
  for cross-validation with three folds.
- **`max_tokens` limits the tokens for CKA and Procrustes.** Eight MEG windows have 34,816.
- **The width of the RBF kernel is relative** to the median distance, because a fixed one would only
  suit one scale of activations.
- **The Jensen-Shannon divergence uses `log1p`.** In float32, the usual formula gives only noise for
  the small changes at the start of a training.
- **Singular values are computed on the CPU,** which always gives the same result and is quick enough
  for such small matrices.
- **Each probed step has its own artifact folder,** `probes/step_<step>/`. Otherwise every step would
  replace the files of the one before.
- **Layer -1 is the patch projection** in the settings of the ablation.

Notes for later phases:

- **`linear_probes.pkl` is tied to a version of scikit-learn,** which the file names. Phase 8 should
  compare it before use, and only open files from our own runs.
- **The fitted probes saw all validation windows.** Their accuracy on these windows is too good. Use
  the cross-validated metrics instead.
- **A probe with ablation takes too long for a web request.** Phase 8 should read the files or run
  it in the background.

## Phase 8: analysis API (2027-01-01)

Branch: `feat/serving-api`

Created:

- `src/lorascope/api/`: settings, schemas, registry client, caches, routes, errors, logs and metrics
- `ProbeRunner.compare_two_adapters`, which compares two adapters with each other
- `make api` and `make openapi`
- Unit tests with a mocked MLflow, and tests over HTTP on a small random encoder and, on the GPU, on
  the released weights and real recordings
- `docs/api.md`

Result: every endpoint answers on the trained adapters. The times are in [api.md](api.md#limitations).

Changes to earlier phases:

- **`read_rows` in `lorascope.data.manifest`** reads a few windows of a tensor file without unpacking all of
  it. Until now, only whole files were loaded.
- **`delta_similarity` is separate** from `delta_similarity_across_adapters`, because the API has
  encoders and not saved adapters.
- **`share_frozen_weights` in `lorascope.lora`** lets adapted encoders use the original's frozen weights.
  `inject_lora` copies them, so eight adapters would have needed eight copies. It replaces the
  TensorFlow variable inside each Keras variable, for which Keras has no public function.
- **`list_modalities` in `lorascope.encoder.weights`** lists the modalities of a weights file.
- **New dependencies:** `pydantic-settings`, `prometheus-client`, and `httpx2` for the tests. Starlette's
  test client now uses `httpx2` and warns about `httpx`.

Decisions that differ from the plan:

- **`latest` stands for the alias `newest`,** because MLflow reserves `latest`. Otherwise nobody could
  promote an older version.
- **CKA between an adapter and the frozen encoder is not symmetric,** and its diagonal is not 1. The
  plan expected both, but they only hold for two encoders with the same activations. The tests check
  them for an adapter against itself, and for an adapter that changes nothing.
- **`/probes/cka` has `log_to_mlflow`.** The plan described it, but left it out of the request.
- **`probe_config.output_dir` is refused** in a request, and `max_tokens` is limited to 4,096.
- **Files of probes have their own endpoint,** `/api/artifacts/<ID>/<name>`, because most results are not
  in MLflow. The newest 200 results are kept.
- **The durations come from one histogram,** that of `prometheus-fastapi-instrumentator`, with buckets of
  up to five minutes. `TimingMiddleware` writes the log line.
- **The corpus and the probes have their own modules,** `corpus.py` and `probing.py`.
- **Undefined similarities are left out,** because JSON has no NaN.
- **MLflow's own tags are not returned.** They hold the user's login name and file paths.

Notes for later phases:

- **There is no authentication,** and the default address is open to the network. Phase 9 should put a
  proxy in front, or publish the port only on the local machine.
- **Probes run one after another in the server process.** More throughput needs workers with a shared
  queue, and there is room for few of them on a GPU with 6 GB.
- **Results are on the disk of one server.** Several servers need shared storage for them.
- **Every adapted encoder builds its own graphs.** The weights are shared, but the first request
  for a version still takes seconds.

## Phase 9: serving and the Docker stack (2027-01-01)

Branch: `feat/deployment`

Created:

- `src/lorascope/serving/`: SavedModel export, promotion, and a client for TensorFlow Serving
- `deploy/`: Compose files for the CPU and the GPU, Dockerfiles of the API and MLflow, and the configuration of
  TensorFlow Serving, Prometheus and Grafana
- `make docker-up`, `docker-up-gpu`, `docker-down`, `docker-build`, `docker-logs`, `docker-ps`,
  `docker-smoke`, `docker-constraints`, `promote` and `test-e2e`
- `scripts/smoke_test.sh`, which checks the running stack, and two Python scripts that it uses
- Unit tests, a test of the MLflow import, and end-to-end tests of the running stack
- `docs/deployment.md`

Result: the stack starts healthy, and a promoted adapter is served within seconds and without a restart. On
the CPU, TensorFlow Serving returns exactly the values of the encoder in a Python process.

Changes to earlier phases:

- **`httpx2` is now a main dependency,** because the client of TensorFlow Serving uses it. The plan named
  `httpx`, whose successor it is.
- **The marker `e2e`** is for tests that need the running stack. `make test-all` leaves them out, because
  one of them changes what is served.

A mistake worth remembering: the first exported SavedModel held the Keras model. TensorFlow's own loader gave
the right outputs, but TensorFlow Serving answered "Could not find variable". Keras had stored each variable
twice, and only the unused copy was restored. The export now holds the TensorFlow variables, and the
round-trip check loads the model in a session, as TensorFlow Serving does.

Decisions that differ from the plan:

- **`encoder_base` is exported,** because the released weights are `safetensors`, which TensorFlow Serving
  cannot load. Both models are in `outputs/serving/`, and the server mounts that folder read-only.
- **SavedModels have two inputs,** the signal and `channel_positions`, because every modality but fMRI needs
  the positions.
- **The first promotion works without a restart.** With the base-only configuration of the plan, TensorFlow
  Serving would never have looked for `encoder_champion`. Its start script adds the model when
  the first version appears.
- **Only the newest promotion counts as "already promoted",** so that one can go back to an earlier adapter.
- **MLflow's artifacts go through the server.** With the plan's `--default-artifact-root`, a client outside of
  the container could not have written them. The server has its own copy of `./mlruns`, whose database
  is in `outputs/mlflow/`.
- **MLflow has version 3.19, not 2,** as in the environment that logs the runs. All images have fixed versions,
  and the Python packages those of `deploy/constraints.txt`.
- **Ports are only open to this machine,** and can be changed in `.env`.
- **CKA is checked for an adapter against itself.** The API has no request that compares the frozen encoder
  with itself.
- **Predictions are tested with real windows or noise,** not zeros. The encoder ignores silent channels, so zeros
  give zeros even if the model is broken.
- **The promotion test needs no GPU,** and is not marked `gpu`.

Notes for later phases:

- **CI without a GPU** can run the unit tests, which include the checks of the Compose files, `docker compose
  config`, and the builds of both CPU images. The weights and recordings are not available there, so the
  smoke test cannot run unchanged.
- **The export tests use small random encoders** and need no weights.

## Phase 10: continuous integration (2027-01-01)

Branch: `ci/pipeline`

Created:

- `.github/workflows/ci.yml`: lint, types, unit tests, image builds and the SavedModel export, for every pull request
  and every push to `main`
- `.github/workflows/gpu-parity.yml`: parity and GPU tests on a self-hosted runner, started by a label
- `.github/dependabot.yml`, a pull request template and two issue templates
- `make ci-lint`, `ci-typecheck`, `ci-test`, `ci-build` and `ci-all`, which run the same commands locally
- `tests/unit/test_ci_config.py`, which checks the rules for these files
- `docs/ci.md`

Result: in a new environment and a checkout without weights, data, or a GPU, every command of the workflow passes, and no
test is skipped for a missing file. The workflows have not run on GitHub yet.

Changes to earlier phases:

- **Tests that need weights, recordings or a GPU are integration tests now.** They had the marker `unit`, and were
  skipped where these are missing, so CI would have passed without running them. Moved to
  `tests/integration/`: `test_encoder_parity.py`, `test_encoder_weights.py`, `test_data_shapes.py`, `test_determinism.py`
  and `test_determinism_repeat.py`. The parts of `test_manifest_schema.py` and `test_split_no_leakage.py` that read
  the corpus are in `test_corpus.py`. What the tests check did not change.
- **Every test is either `unit` or `integration`.** `tests/conftest.py` stops pytest otherwise, and fails a unit test that
  uses files or servers that CI does not have. It found a test of the API settings that read a file in `~/refs`.
- **`make test` no longer compares the encoder with PyTorch.** `make parity` and `make test-all` do.
- **`pytest-xdist` is a new development dependency.** The unit tests run in four processes.
- **Coverage is measured with Python's own monitoring** (`core = "sysmon"`), because the default slowed the training tests
  down by half.

Decisions that differ from the plan:

- **Newer versions of the actions.** The plan named versions that run on Node 20, which GitHub removed from its runners in
  September 2026.
- **CI installs the versions in `deploy/constraints.txt`,** so that a pull request does not fail because of a release
  of some dependency.
- **The MLflow image is built from the repository root,** also by `make ci-build`, because its Dockerfile copies files
  from `deploy/`.
- **Each image has its own build cache.** With a common one, the second would overwrite the first.
- **The GPU workflow fails without weights or a GPU,** and also installs TensorFlow's CUDA libraries. The package does not ask
  for them, so without this TensorFlow would not find the GPU.
- **Dependabot leaves out the `nvidia-*` packages,** because TensorFlow needs exact versions of them.
- **The pull request template does not mention a changelog,** because there is none.

Notes for later phases:

- **The repository is public.** Its README could show the status of the CI.
- **No self-hosted runner is registered,** and the label `run-gpu-parity` does not exist yet.

## Phase 11: documentation and release 0.1.0 (2027-01-01)

Branch: `docs/release`

Created:

- `scripts/demo.sh`, with `make demo` and `make demo-teardown`: the whole pipeline once, on the CPU
- `docs/reproduction.md`, `docs/limitations.md`, `docs/release-notes.md`
- `CHANGELOG.md`, `CONTRIBUTING.md`, `CITATION.cff`
- `tests/integration/test_demo_smoke.py`, the only new test

Rewritten: `README.md`. Changed: `docs/architecture.md` has an overview of the whole system and a reading guide. The version
is 0.1.0.

Result:

- **`make demo` passes on the CPU,** in a new clone without any earlier run. It took 10:00 minutes, of which 5:06 were the
  training and about 4 the building and starting of the stack. This is MLflow run `c0b11eba52fa4daa8367e45d636cd208`, from commit
  `c5bb9b596e`. The README and [reproduction.md](reproduction.md#expected-values) show its numbers.
- **`DEMO_TEARDOWN=1 make demo` passes, too.** With images already built and the real adapters in MLflow, it took 7:14
  minutes, and also compared two adapters.
- **Repeated runs agree.** The real run `4a0e8b90`, trained again for 1000 steps on the GPU, gave the same losses to the last
  digit. Repeats of the demo's run on the CPU and the GPU changed the losses by less than 1e-6.
- **All tests pass:** unit, integration, parity, GPU, and the end-to-end tests against a running stack.
- **The workflows of phase 10 have run on GitHub since,** and passed for
  [pull request 10](https://github.com/chetancrs7/LoRAscope/pull/10).
- **The first attempt failed** in the smoke test, which uses the recordings of `eeg_oddball`. The demo now checks for them
  before it starts anything.

Decisions that differ from the plan:

- **The smoke test runs after the training and the promotion,** not before. Its probes need an adapter in MLflow, and a fresh
  clone has none.
- **The demo registers its adapter as `lorascope-demo`.** With the default name, a run of 100 steps would become the newest
  adapter of `eeg_rest_pd`, which was trained for 1000.
- **The demo passes `--cpu`,** because training refuses to run without a GPU otherwise.
- **The demo also needs the Python environment, the converted weights and the data.** Docker alone is not enough, since the
  training and the SavedModel export run outside the containers. The README says so before the three commands.
- **The demo was committed before it ran,** so that its run names a commit that contains it. The documents with its results
  followed.
- **The citation names "LoRAscope contributors",** like the licence. [release-notes.md](release-notes.md) says how to name
  people.

Notes for later phases:

- **The tag `v0.1.0` is local.** [release-notes.md](release-notes.md) lists the steps for publishing it.
- **The stack never ran in the project's own folder,** only in clones on the Windows side, because Docker Desktop's WSL
  integration is off for the distribution.
