# Continuous integration

Every pull request into `main`, and every push to it, has to pass the workflow
[`ci.yml`](../.github/workflows/ci.yml). It shows that the code lints, type-checks, passes its unit tests,
exports a valid SavedModel, and builds into Docker images. It runs on GitHub's own machines, which have no GPU, no
model weights and no recordings.

**A green CI does not show that the encoder still matches PyTorch, that training works on a GPU, or that the Docker
stack runs.** [What CI cannot verify](#what-ci-cannot-verify) lists this in full.

## What runs

| Job | Commands | Why | Waits for |
|---|---|---|---|
| `lint` | `ruff check src tests`<br>`ruff format --check src tests` | style, imports, common mistakes | |
| `typecheck` | `mypy src` | wrong types | |
| `test` | `pytest -m unit -n 4 --dist loadfile --cov=lorascope …` | behaviour of every module; the coverage report is kept as an artifact | `lint`, `typecheck` |
| `build` | `docker build` of `deploy/Dockerfile.api` and `deploy/Dockerfile.mlflow` | the images still build; they are not pushed anywhere | `lint`, `typecheck`, `test` |
| `savedmodel-export` | `pytest -m unit tests/unit/test_serving_export.py` | the exported model loads and gives the encoder's outputs | `test` |

A new push to the same branch cancels the run before it.

All jobs install the exact versions in `deploy/constraints.txt`, which are also those of the Docker images. So a
pull request does not fail because some dependency had a release that day.

### Unit tests

CI runs the tests with the marker `unit`, and no others. Every test is either `unit` or `integration`:

- **`unit`** tests run on any machine. They use small encoders with random weights
  (`tests/small_encoder.py`), generated signals, and the files in `tests/fixtures/`.
- **`integration`** tests need the model weights, the corpus that DVC tracks, a GPU, or a running service. They
  can also have the markers `gpu`, `parity`, `e2e` and `slow`, which unit tests cannot have.

`tests/conftest.py` enforces this. A wrong combination of markers stops pytest. A unit test that opens a file in
`~/refs`, `data/`, `outputs/` or `mlruns/`, or that connects to a server, fails on every machine. Without this, it would
pass where these exist, and be skipped in CI without anybody noticing. The check covers Python code in the test's own
process. It does not see what subprocesses or C libraries open.

Each test file runs in one of four processes (`-n 4 --dist loadfile`). The tests of a file share small models, so the
files are not split. On four cores of a laptop they take about four minutes.

## What does not run

| Not in CI | Why | Locally |
|---|---|---|
| Parity with PyTorch | needs the model weights, which are not in the repository | `make parity` |
| GPU tests | GitHub's standard machines have no GPU | `make test-gpu` |
| Integration tests | need weights, recordings or a GPU | `make test-all` |
| Docker Compose stack | serves the real encoder, so it needs the weights | `make docker-up`, `make docker-smoke`, `make test-e2e` |
| MLflow server | is part of the stack; unit tests use a temporary store or a replacement | `make docker-up` |
| DVC pipeline | needs the DVC remote, which is a local folder, or a download of all recordings | `make data-all`, `make data-check` |
| Training | needs a GPU and recordings | `make train-smoke` |

## What CI cannot verify

- **Numerical parity.** A change to the encoder can pass CI and still give other outputs than PyTorch. Run
  `make parity`.
- **The real weights.** CI does not load them, so it does not notice if the weight mapping breaks.
- **GPU behaviour:** memory use, mixed precision, determinism, and the CUDA libraries.
- **The corpus.** The manifest, the tensors and the splits are checked only where the data is. The rules for
  splits and manifests are tested in CI, with made-up ones.
- **The running stack.** CI builds the images and checks the Compose files, but does not start a container.
- **The GPU image** of the API, which has 13.7 GB.
- **Results.** Nothing in CI trains an adapter on recordings or repeats a measurement.
- **`scripts/`** is linted by `make lint` and the pre-commit hooks, not by CI.

Before merging a change to `encoder/`, `lora/`, `training/` or `data/`, run `make test-all` on a machine with a GPU,
the weights and the data, or start the workflow below.

## GPU parity on request

[`gpu-parity.yml`](../.github/workflows/gpu-parity.yml) runs `pytest -m parity` and `pytest -m gpu`. It starts when
somebody adds the label `run-gpu-parity` to a pull request, or from the *Actions* tab. Only people with triage
rights can add labels.

It needs a self-hosted runner. **None is registered at the moment,** so the workflow would wait for one, and
fail after a day. To set one up:

1. Create the label: `gh label create run-gpu-parity`.
2. Register a runner for the repository (*Settings → Actions → Runners*), with the additional label `gpu`. Its version
   must be 2.327.1 or newer, because the actions use Node 24.
3. The machine needs Linux, an NVIDIA driver, and these files in the home folder of the runner's user:
   `~/refs/weights/universal-brain-xtiny-npz/` and `~/refs/universal-brain.pin`.

Missing weights or a missing GPU make the workflow fail, not skip. Tests that need recordings are skipped, because a
fresh checkout has none.

**The repository is public, and a self-hosted runner runs the code of the pull request on your machine.** Read
all changes before adding the label, in particular for forks. Later pushes do not start the workflow
again. To repeat it, read the new changes, then remove the label and add it again. Stop the runner when it is not
needed.

## Running the checks locally

With the `dev-tf` environment active:

| Command | Same as the job |
|---|---|
| `make ci-lint` | `lint` |
| `make ci-typecheck` | `typecheck` |
| `make ci-test` | `test`, and `savedmodel-export`, whose tests it includes |
| `make ci-build` | `build`; needs Docker |
| `make ci-all` | all of them |

`tests/unit/test_ci_config.py` fails if the commands in the Makefile and the workflow differ. Two differences are
intended: CI also writes `coverage.xml`, and `make ci-test` hides the GPU, because CI has none. If
`docker` is not on the path, name it: `make ci-build DOCKER=/path/to/docker`.

## Pinned actions

Every action is named by the 40 characters of a commit, with the release in a comment:

```yaml
- uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1  # v7.0.1
```

A tag can be moved to other code later, and a commit cannot. Only actions of `actions/` and `docker/` are used. An
action of anybody else needs a reason in a comment. To look up the commit of a release:

```sh
gh api repos/actions/checkout/commits/v7.0.1 --jq .sha
```

The actions must run on Node 24. GitHub removed Node 20 from its runners in September 2026, and with it the
runtime of `checkout@v4`, `setup-python@v5`, `upload-artifact@v4`, `setup-buildx-action@v3` and
`build-push-action@v6`.

## Dependabot

[`dependabot.yml`](../.github/dependabot.yml) opens pull requests once a week, at most five for each of these:

| Covers | Files | Remarks |
|---|---|---|
| Python packages | `pyproject.toml`, `deploy/constraints.txt` | minor and patch versions come together in one pull request, and each major version in its own |
| Actions | `.github/workflows/` | changes the commit and the comment |
| Base images | `deploy/Dockerfile.*` | |

CI tests each of them, but nothing is merged by itself. After a new version of TensorFlow, Keras or NumPy, also
run `make parity` and `make test-gpu`.

It does not update the image versions in `deploy/docker-compose*.yml`. The `nvidia-*` packages are left out on purpose:
TensorFlow asks for exact versions of them, and CI could not tell if one is wrong. To update them, upgrade TensorFlow in
`dev-tf` and run `make docker-constraints`.

## Adding a job

```yaml
  my-check:
    name: what it checks
    needs: [lint, typecheck]
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@<40 characters>  # vX.Y.Z
        with:
          persist-credentials: false
      - run: the command
```

- [ ] It gives the same result every time, and needs no GPU, weights, recordings or server.
- [ ] Every action is pinned to a commit, with its release in a comment.
- [ ] It has a `timeout-minutes`, and no `permissions` of its own.
- [ ] It uploads at most 50 MB, and pushes nothing.
- [ ] A `make ci-…` target runs the same command.
- [ ] `tests/unit/test_ci_config.py` and the table above know about it.

## Secrets

No secrets are used. The workflows can only read the repository, and never use the trigger that would give a pull
request from a fork more rights. If a future job needs a secret, add it via GitHub Environments with a clear owner,
in a workflow of its own that does not run for pull requests.
