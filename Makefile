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
	data-download data-preprocess data-split data-tensorize data-manifest data-all data-check \
	docker-prepare docker-build docker-up docker-up-gpu docker-down docker-logs docker-ps \
	docker-smoke docker-constraints promote test-e2e \
	ci-lint ci-typecheck ci-test ci-build ci-all demo demo-teardown

lint: check-env
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m mypy src

format: check-env
	$(PYTHON) -m ruff check --fix src tests scripts
	$(PYTHON) -m ruff format src tests scripts

# The unit tests. They need no GPU, weights or data.
test: check-env
	$(PYTHON) -m pytest

# All tests but test-e2e. Those that need weights, data or a GPU are skipped where these are
# missing.
test-all: check-env
	$(PYTHON) -m pytest -m "not e2e"

# These need `make docker-up`. They promote another adapter, and then the earlier one again.
test-e2e: check-env
	LORASCOPE_REQUIRE=stack $(PYTHON) -m pytest -m e2e

# These two are about the weights and the GPU, so here a missing one is a failure.
test-gpu: check-env
	LORASCOPE_REQUIRE=weights,gpu $(PYTHON) -m pytest -m gpu

parity: check-env
	LORASCOPE_REQUIRE=weights $(PYTHON) -m pytest -m parity

# What CI runs (docs/ci.md), with the same commands. tests/unit/test_ci_config.py compares them.
ci-lint: check-env
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

ci-typecheck: check-env
	$(PYTHON) -m mypy src

# CI has no GPU, so this one is hidden.
ci-test: check-env
	CUDA_VISIBLE_DEVICES=-1 $(PYTHON) -m pytest -m unit -n 4 --dist loadfile \
	  --cov=lorascope --cov-report=term-missing

ci-build:
	$(DOCKER) build -f deploy/Dockerfile.api -t lorascope-api:local .
	$(DOCKER) build -f deploy/Dockerfile.mlflow -t lorascope-mlflow:local .

ci-all: ci-lint ci-typecheck ci-test ci-build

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

# The Docker stack (docs/deployment.md). Its settings are in .env, which is optional.
-include .env
DOCKER ?= docker
MODALITY ?= eeg
COMPOSE = GIT_SHA=$$(git rev-parse HEAD) \
	GIT_DIRTY=$$(test -z "$$(git status --porcelain)" && echo false || echo true) \
	ENCODER_REPO_SHA=$$(cat ~/refs/universal-brain.pin) HOST_UID=$$(id -u) HOST_GID=$$(id -g) \
	$(DOCKER) compose $(if $(wildcard .env),--env-file .env) -f deploy/docker-compose.yml
WITH_GPU = -f deploy/docker-compose.gpu.yml

# Docker would create missing folders as root. The frozen encoder is exported once.
docker-prepare:
	@mkdir -p mlruns outputs/mlflow outputs/serving
	@test -f outputs/serving/encoder_base/1/metadata.json || \
	CUDA_VISIBLE_DEVICES=-1 $(PYTHON) -m lorascope.serving.export --modality $(MODALITY)

docker-build:
	$(COMPOSE) build

docker-up: docker-prepare
	$(COMPOSE) up -d --build --wait

docker-up-gpu: docker-prepare
	$(COMPOSE) $(WITH_GPU) up -d --build --wait

docker-down:
	$(COMPOSE) down

docker-logs:
	$(COMPOSE) logs -f --tail=100

docker-ps:
	$(COMPOSE) ps

docker-smoke: check-env
	PYTHON="$(PYTHON)" DOCKER="$(DOCKER)" bash scripts/smoke_test.sh

# Everything once, on the CPU (docs/reproduction.md). The stack keeps running, unless DEMO_TEARDOWN=1.
demo: check-env
	PYTHON="$(PYTHON)" DOCKER="$(DOCKER)" bash scripts/demo.sh

# Stops the stack and deletes the demo's answers. The demo's run and adapter stay in MLflow.
demo-teardown: docker-down
	rm -rf outputs/demo

# The versions in the active environment, which the images then use too
docker-constraints:
	{ echo "# The versions in the environment dev-tf, for the Docker images."; \
	  echo "# Made by: make docker-constraints"; \
	  uv pip freeze --exclude-editable; } > deploy/constraints.txt

# Serve the adapter that the alias champion points to. VERSION=<n> first points it to a version.
# For example: make promote ADAPTER=lorascope-eeg_rest_pd VERSION=1
promote: check-env
	@test "$(origin ADAPTER)" != file || { \
	  echo "Usage: make promote ADAPTER=lorascope-<condition> [VERSION=<n>]" >&2; exit 2; }
	@CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3 $(PYTHON) -m lorascope.serving.promote \
	  --adapter $(ADAPTER) --alias $(or $(ALIAS),champion) $(if $(VERSION),--version $(VERSION)) \
	  --serving-model encoder_champion --serving-dir outputs/serving/encoder_champion \
	  --tracking-uri $(or $(LORASCOPE_TRACKING_URI),http://localhost:$(or $(MLFLOW_PORT),5000))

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
