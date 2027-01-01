#!/usr/bin/env bash
# Starts TensorFlow Serving. The model encoder_champion is added as soon as it has a version, at the
# start or later, without a restart.
set -euo pipefail
CONFIGS=/etc/tfserving
ACTIVE=/tmp/models.config

has_champion() { compgen -G "/models/encoder_champion/[0-9]*/saved_model.pb" > /dev/null; }

if has_champion; then
    cp "$CONFIGS/models.config" "$ACTIVE"
else
    cp "$CONFIGS/models.config.base-only" "$ACTIVE"
    (
        until has_champion; do sleep 2; done
        cp "$CONFIGS/models.config" "$ACTIVE.new"
        mv "$ACTIVE.new" "$ACTIVE"
    ) &
fi

# The first interval is for changes of the file, and so for the first promotion. The second one
# is for new versions of a model, and so for every later promotion.
exec tensorflow_model_server \
    --port=8500 \
    --rest_api_port=8501 \
    --model_config_file="$ACTIVE" \
    --model_config_file_poll_wait_seconds=10 \
    --file_system_poll_wait_seconds=1 \
    --monitoring_config_file="$CONFIGS/monitoring.config"
