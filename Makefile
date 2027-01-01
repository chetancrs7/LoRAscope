# LoRAscope developer tasks. Activate the dev-tf environment first:
#   source ~/refs/envs/dev-tf/bin/activate

SHELL := /bin/sh
PYTHON ?= python

# The condition for `make train` and `make config-check`, and further settings for training,
# for example: make train CONDITION=fnirs_walking ARGS="seed=1 max_steps=200"
CONDITION ?= eeg_oddball
ARGS ?=

.PHONY: lint format test test-all test-gpu parity clean env-info check-env \
	config-check train train-smoke probe api openapi \
	data-download data-preprocess data-split data-tensorize data-manifest data-all data-check

lint: check-env
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src

format: check-env
	$(PYTHON) -m ruff check --fix src tests scripts
	$(PYTHON) -m ruff format src tests scripts

# The fast unit tests on the CPU. Those that need the model weights are skipped without them.
test: check-env
	$(PYTHON) -m pytest

# All tests. Those that need weights, data or a GPU are skipped where these are missing.
test-all: check-env
	$(PYTHON) -m pytest -m ""

# These two are about the weights and the GPU, so here a missing one is a failure.
test-gpu: check-env
	LORASCOPE_REQUIRE=weights,gpu $(PYTHON) -m pytest -m gpu

parity: check-env
	LORASCOPE_REQUIRE=weights $(PYTHON) -m pytest -m parity

# The data pipeline (docs/data.md). Each target also runs the earlier stages that are out of
# date, and none that is up to date.
data-download data-preprocess data-split data-tensorize data-manifest: check-env
	dvc repro $(@:data-%=%)

data-all: check-env
	dvc repro

data-check: check-env
	$(PYTHON) -m lorascope.data.manifest --validate

# Training (docs/training.md). config-check prints the resolved settings of a condition.
config-check: check-env
	@$(PYTHON) -m lorascope.training.config -c configs/train/base.yaml condition=$(CONDITION)

train: check-env
	$(PYTHON) -m lorascope.training.train -c configs/train/$(CONDITION).yaml $(ARGS)

train-smoke: check-env
	TF_DETERMINISTIC_OPS=1 $(PYTHON) -m lorascope.training.train -c configs/train/smoke.yaml $(ARGS)

# Compare the encoder with and without an adapter (docs/probes.md). ADAPTER is a folder or an
# MLflow address, and defaults to the newest registered adapter of the condition.
ADAPTER ?= models:/lorascope-$(CONDITION)@newest

probe: check-env
	@$(PYTHON) -m lorascope.probes.run --adapter $(ADAPTER) --condition $(CONDITION) $(ARGS)

# The analysis API (docs/api.md). Its settings are the environment variables LORASCOPE_*.
api: check-env
	LORASCOPE_GIT_SHA=$$(git rev-parse HEAD) \
	LORASCOPE_GIT_DIRTY=$$(test -z "$$(git status --porcelain)" && echo false || echo true) \
	$(PYTHON) -m lorascope.api

openapi: check-env
	$(PYTHON) -m lorascope.api --openapi outputs/openapi.json

clean: check-env
	rm -rf build dist htmlcov .coverage .coverage.* .pytest_cache .mypy_cache .ruff_cache .hypothesis
	find src tests scripts -type d \( -name __pycache__ -o -name '*.egg-info' \) -prune -exec rm -rf {} +

env-info: check-env
	@TF_CPP_MIN_LOG_LEVEL=3 $(PYTHON) -c "\
	import platform, tensorflow as tf; \
	gpus = tf.config.list_physical_devices('GPU'); \
	names = [tf.config.experimental.get_device_details(g).get('device_name', 'unknown') for g in gpus]; \
	print('python', platform.python_version()); \
	print('tensorflow', tf.__version__); \
	print('cuda available', bool(gpus)); \
	print('gpu name', ', '.join(names) or 'none')"
	@$(PYTHON) -m ruff --version
	@$(PYTHON) -m mypy --version
	@$(PYTHON) -m pytest --version

# Stops with Python's own error if TensorFlow cannot be imported.
check-env:
	@out=$$($(PYTHON) -c "import tensorflow" 2>&1) || { \
	  printf '%s\n' "$$out" | tail -n 3 >&2; \
	  echo "ERROR: cannot import tensorflow. Activate the dev-tf environment:" >&2; \
	  echo "  source ~/refs/envs/dev-tf/bin/activate" >&2; \
	  exit 1; }
