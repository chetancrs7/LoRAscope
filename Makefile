# LoRAscope developer tasks. Activate the dev-tf environment first:
#   source ~/refs/envs/dev-tf/bin/activate

SHELL := /bin/sh
PYTHON ?= python

.PHONY: lint format test test-gpu parity clean env-info check-env \
	data-download data-preprocess data-split data-tensorize data-manifest data-all data-check

lint: check-env
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src

format: check-env
	$(PYTHON) -m ruff check --fix src tests scripts
	$(PYTHON) -m ruff format src tests scripts

# Tests that need the model weights or a GPU are skipped where those are missing.
test: check-env
	$(PYTHON) -m pytest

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
