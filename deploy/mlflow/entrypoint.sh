#!/bin/sh
# Starts the MLflow server. The database is filled from the local ./mlruns at the first start.
set -eu
python import_store.py /import /mlflow
# Clients send and get files through the server (mlflow-artifacts:/), so they need no access to
# its disk. The server only answers requests for the names listed here.
exec mlflow server \
    --backend-store-uri sqlite:////mlflow/mlflow.db \
    --serve-artifacts --artifacts-destination /mlflow/artifacts \
    --allowed-hosts "mlflow:*,localhost:*,127.0.0.1:*" \
    --workers 1 --host 0.0.0.0 --port 5000
