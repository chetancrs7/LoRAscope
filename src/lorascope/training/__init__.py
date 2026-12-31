"""Trains LoRA adapters and tracks the runs with MLflow. See docs/training.md.

This package imports nothing by itself, so that ``mlflow_flavour`` can be used for serving
without Hydra and the training code.
"""

import os

# MLflow reports its usage to its developers unless told not to before it is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
