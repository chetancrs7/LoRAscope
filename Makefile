# LoRAscope developer tasks. Activate the dev-tf environment first:
#   source ~/refs/envs/dev-tf/bin/activate

SHELL := /bin/sh
PYTHON ?= python

.PHONY: lint format test test-gpu parity clean env-info check-env

# pytest exits with 5 when it collects no tests. That is expected while the repository
# has none, so it is reported instead of failing the target. Remove this exception once
# the first tests exist, or an empty test run would look like a pass.
define run_pytest
@$(PYTHON) -m pytest $(1); rc=$$?; \
if [ $$rc -eq 5 ]; then echo "NOTE: no tests collected (pytest exit code 5)"; exit 0; fi; \
exit $$rc
endef

lint: check-env
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy src

format: check-env
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

test: check-env
	$(call run_pytest,)

test-gpu: check-env
	$(call run_pytest,-m gpu)

parity: check-env
	$(call run_pytest,-m parity)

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
