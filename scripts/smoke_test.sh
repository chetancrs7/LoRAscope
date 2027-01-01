#!/usr/bin/env bash
# Checks the running Docker stack: `make docker-smoke`. Needs no GPU. Ends with a summary, and with
# exit code 1 if a check failed.
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi

PYTHON=${PYTHON:-python}
DOCKER=${DOCKER:-docker}
API=http://localhost:${API_PORT:-8000}
TFS=http://localhost:${TFSERVING_REST_PORT:-8501}
MLF=http://localhost:${MLFLOW_PORT:-5000}
PROM=http://localhost:${PROMETHEUS_PORT:-9090}
GRAF=http://localhost:${GRAFANA_PORT:-3000}
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3

results=() failed=0
pass() { results+=("PASS  $1"); }
fail() { results+=("FAIL  $1"); failed=1; }
skip() { results+=("SKIP  $1"); }
# check NAME COMMAND…   shows the command's output
check() {
    local name=$1; shift
    echo "==> $name"
    if "$@"; then pass "$name"; else fail "$name"; fi
}

reachable() {
    local name=$1 url=$2
    for _ in $(seq 60); do
        if curl -fsS -m 5 -o /dev/null "$url" 2>/dev/null; then pass "$name answers"; return; fi
        sleep 2
    done
    echo "no answer from $url"; fail "$name answers"
}
get() { curl -fsS -m 30 "$1" && echo; }

# Prometheus asks every 15 seconds, so right after the start it knows nothing yet.
targets_up() {
    local answer
    for _ in $(seq 20); do
        answer=$(curl -fsS -m 10 "$PROM/api/v1/targets" | "$PYTHON" -c '
import json, sys
targets = json.load(sys.stdin)["data"]["activeTargets"]
print(sorted((t["labels"]["job"], t["health"]) for t in targets))
sys.exit(len(targets) != 3 or any(t["health"] != "up" for t in targets))') && { echo "$answer"; return 0; }
        sleep 2
    done
    echo "$answer"; return 1
}
# Waits until Prometheus has a value for a metric.
has_metric() {
    for _ in $(seq 20); do
        if curl -fsS -m 10 -G "$PROM/api/v1/query" --data-urlencode "query=count({__name__=\"$1\"})" \
            | grep -q '"value"'; then echo "$1"; return 0; fi
        sleep 2
    done
    echo "Prometheus has no $1"; return 1
}
metrics_arrive() {
    has_metric http_request_duration_seconds_bucket \
        && has_metric :tensorflow:serving:request_latency_bucket \
        && has_metric :tensorflow:serving:request_count
}
dashboard() {
    curl -fsS -m 10 -u admin:admin "$GRAF/api/dashboards/uid/lorascope" | "$PYTHON" -c '
import json, sys
panels = json.load(sys.stdin)["dashboard"]["panels"]
print(f"{len(panels)} panels:", *(panel["title"] for panel in panels), sep="\n  ")
sys.exit(len(panels) < 5)' && curl -fsS -m 10 -u admin:admin \
        "$GRAF/api/datasources/uid/prometheus/health" && echo
}

echo "==> waiting for the services"
reachable "analysis API" "$API/healthz"
reachable "MLflow" "$MLF/health"
reachable "TensorFlow Serving" "$TFS/v1/models/encoder_base"
reachable "Prometheus" "$PROM/-/ready"
reachable "Grafana" "$GRAF/api/health"

check "/version" get "$API/version"
check "/readyz" get "$API/readyz"

models=(encoder_base)
if compgen -G "outputs/serving/encoder_champion/[0-9]*/saved_model.pb" > /dev/null; then
    models+=(encoder_champion)
else
    skip "encoder_champion: no adapter is promoted yet (make promote ADAPTER=<name>)"
fi
for model in "${models[@]}"; do
    check "TensorFlow Serving gives the same output as the process: $model" \
        "$PYTHON" -m scripts.check_in_process_parity "$model" --tfserving-url "$TFS" --tracking-uri "$MLF"
done
check "probes: CKA" "$PYTHON" -m scripts.smoke_probes "$API"
check "Prometheus reaches every target" targets_up
check "Prometheus has the metrics of the dashboard" metrics_arrive
check "Grafana has the dashboard and reaches Prometheus" dashboard

echo "==> last log lines of every service"
"$DOCKER" compose -p "${COMPOSE_PROJECT_NAME:-lorascope}" logs --tail=20 2>&1 | cut -c1-200

echo
echo "==> summary after ${SECONDS} s"
printf '%s\n' "${results[@]}"
if [ "$failed" = 0 ]; then echo "SMOKE PASSED"; else echo "SMOKE FAILED"; fi
exit "$failed"
