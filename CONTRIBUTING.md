# Contributing

Bug reports and ideas are welcome as
[issues](https://github.com/chetancrs7/LoRAscope/issues/new/choose). There is a template for
[bugs](.github/ISSUE_TEMPLATE/bug_report.md) and one for [features](.github/ISSUE_TEMPLATE/feature_request.md).

## Set up

You need Linux, Python 3.12 and Git. On Ubuntu, `python3.12 -m venv` also needs the package `python3.12-venv`. LoRAscope is
developed in Ubuntu 24.04 under WSL2, and has not been tried on macOS.

```bash
git clone https://github.com/chetancrs7/LoRAscope.git lorascope && cd lorascope
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]" --constraint deploy/constraints.txt
pre-commit install
make test
```

- **The constraints** are the versions that CI and the Docker images use, too.
- **For a GPU,** add `"tensorflow[and-cuda]"` to the `pip install` command. `make env-info` shows whether TensorFlow
  finds it.
- **The docs call this environment `dev-tf`.** On the maintainer's machine it is in `~/refs/envs/dev-tf`, but any place
  works. Keep it active when you commit, because the mypy hook uses it.
- **PyTorch needs an environment of its own,** called `ref-torch`. Never install it next to TensorFlow. Only the scripts in
  `scripts/reference/` use it, which convert the weights and make the fixtures.

The unit tests need nothing else. Training, probes of the real model and the demo also need the weights and the data:
see [docs/reproduction.md](docs/reproduction.md#prerequisites).

## Branches

Branch from `main`, and name the branch after the kind of change: `feat/…`, `fix/…`, `docs/…`, `ci/…` or `chore/…`. Every
change reaches `main` through a pull request.

## Commits

Several small commits are better than a big one. A title has a type as in
[Conventional Commits](https://www.conventionalcommits.org/), a [gitmoji](https://gitmoji.dev/), and a short summary in lower
case, as an instruction and without a full stop:

| Type | Gitmoji | Example, without the gitmoji |
|---|---|---|
| `feat` | `:sparkles:` | `feat: add a client for tensorflow serving` |
| `fix` | `:bug:` | `fix: keep the channel order of the recording` |
| `docs` | `:memo:` | `docs: describe the deployment` |
| `test` | `:white_check_mark:` | `test: check the running stack and the hot reload` |
| `refactor` | `:recycle:` | `refactor: share the lookup of adapters` |
| `chore` | `:wrench:` | `chore: run the unit tests in parallel` |
| `ci` | `:construction_worker:` | `ci: check every pull request with pinned actions` |

The gitmoji goes between the colon and the summary, as the character itself.

## Tests

| Command | Selects |
|---|---|
| `make test` | `unit`: needs no weights, data, GPU or server. CI runs these |
| `make test-all` | everything but `e2e`. Skips tests whose weights, data or GPU are missing |
| `make test-gpu` | `gpu`: fails without a GPU |
| `make parity` | `parity`: compares the encoder with PyTorch, and fails without the weights |
| `make test-e2e` | `e2e`: needs the running Docker stack |

- **Every test is either `unit` or `integration`.** pytest stops if a test has neither or both.
- **A unit test may not touch** `~/refs`, `data/`, `outputs/` or `mlruns/`, or connect to a server.
  `tests/conftest.py` makes it fail then, because CI has none of these. `tests/small_encoder.py` builds tiny encoders
  with random weights.
- **Run one program at a time on the GPU.** TensorFlow reserves most of its memory.

## Style

- `make format` applies ruff, and `make lint` checks it. Lines have up to 100 characters.
- mypy is strict for `src/`. Tests and scripts are not type-checked.
- `make ci-all` runs everything that CI runs. [docs/ci.md](docs/ci.md) explains it.
- Documentation uses plain words and no emoji. A number needs a source: a test, a command or an MLflow run.

## Add a probe

- [ ] `src/lorascope/probes/<name>.py`: functions that take activations, attention maps or weights. They never influence
      the training.
- [ ] `src/lorascope/probes/config.py` and the section `probes` of `configs/train/base.yaml`: its settings
- [ ] `src/lorascope/probes/runner.py`: a method `_run_<name>` that writes metrics and artifacts, called by `run`
- [ ] `tests/unit/test_<name>.py`: cases whose answer is known, or a comparison with NumPy or SciPy
- [ ] `docs/probes.md`: what it measures, how to read it, its metrics, its files, and its limitations
- [ ] `make probe CONDITION=eeg_rest_pd` shows its metrics

## Add a condition

- [ ] The dataset's licence allows it, and the encoder supports the modality
- [ ] `configs/data/<name>.yaml`: dataset, people and preprocessing
- [ ] `dvc.yaml`: the name in the list `conditions`
- [ ] `configs/lora/<name>.yaml`: rank, scaling and targets
- [ ] `configs/train/<name>.yaml`: batch size and number of steps
- [ ] `make data-all`, `make config-check CONDITION=<name>` and `make test-all` succeed
- [ ] `docs/data.md`: the tables of conditions, and its licence

[docs/data.md](docs/data.md#add-a-condition) has the details. A new modality also needs a function in
`src/lorascope/data/preprocess.py`.

## Pull requests

The [template](.github/pull_request_template.md) asks for:

- [ ] `make ci-lint`, `make ci-typecheck` and `make ci-test` pass locally
- [ ] The docs are updated, if users notice the change, and so is [CHANGELOG.md](CHANGELOG.md)
- [ ] CI passes

CI has no GPU, weights or recordings. For changes to the encoder, the LoRA layers, the training or the data pipeline, also
give the result of `make test-all`, `make test-gpu` or `make parity`.

## Licence

Contributions are licensed under [MIT](LICENSE), like the rest of the code. Do not add code that only works if the
CC BY-NC 4.0 weights are redistributed, and never commit weights, SavedModels, adapters or recordings.
