#!/usr/bin/env bash
# LoRAscope from end to end, on the CPU: `make demo`. It starts the Docker stack, trains a short
# adapter with probes, serves it, and asks the analysis API what the adapter changed.
# docs/reproduction.md lists what it needs and explains what it writes to outputs/demo/.
#
# The stack keeps running afterwards. DEMO_TEARDOWN=1 stops it at the end of a successful demo.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHON=${PYTHON:-python} DOCKER=${DOCKER:-docker}
export CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3
OUT=outputs/demo
CONDITION=eeg_rest_pd # the smallest one
# 100 steps lower the validation loss clearly, and take minutes on a CPU. The warm-up of the
# learning rate alone takes 50 steps, so a shorter run would hardly leave a trace in the probes.
STEPS=100
# Its own names: a short demo run must not replace the newest real adapter of the condition.
ADAPTER=lorascope-demo

number=0 current="start"
step() { number=$((number + 1)); current=$1; echo; echo "==> $number. $1 (after ${SECONDS} s)"; }
stop() { echo "ERROR: $1" >&2; exit 1; }
trap 'code=$?; [ "$code" = 0 ] || echo "DEMO FAILED in step $number: $current" >&2' EXIT

step "Check what the demo needs"
if [ ! -f .env ]; then
    cp .env.example .env
    echo "made .env from .env.example"
fi
set -a; . ./.env; set +a
WEIGHTS=${LORASCOPE_WEIGHTS_DIR:-$HOME/refs/weights}
export LORASCOPE_WEIGHTS=$WEIGHTS/universal-brain-xtiny-npz/encoder.npz
API=http://localhost:${API_PORT:-8000}
TFS=http://localhost:${TFSERVING_REST_PORT:-8501}
MLF=http://localhost:${MLFLOW_PORT:-5000}

command -v curl > /dev/null || stop "curl is missing"
"$DOCKER" info > /dev/null 2>&1 || stop "Docker does not answer. Is it running?"
"$DOCKER" compose version || stop "Docker Compose 2 is missing"
"$PYTHON" -c "import lorascope.training.train" 2> /dev/null \
    || stop "$PYTHON cannot import lorascope. Activate its environment (CONTRIBUTING.md)"
[ -d "$WEIGHTS" ] || stop "LORASCOPE_WEIGHTS_DIR in .env is $WEIGHTS, which does not exist"
[ -f "$LORASCOPE_WEIGHTS" ] || stop "$LORASCOPE_WEIGHTS is missing (docs/reproduction.md)"
for file in weights.meta.txt universal-brain.pin; do
    [ -f "$HOME/refs/$file" ] || stop "$HOME/refs/$file is missing (docs/reproduction.md)"
done
# The smoke test uses the first EEG condition in the manifest, which is eeg_oddball.
for file in data/manifest.json data/processed/$CONDITION data/processed/eeg_oddball; do
    [ -e "$file" ] || stop "$file is missing. Run make data-all (docs/data.md)"
done
rm -rf "$OUT"
mkdir -p "$OUT"

step "Start the stack"
make docker-up

step "Wait until the services are ready"
# Compose has waited for the health checks. /readyz also checks MLflow, the data and the weights.
for _ in $(seq 60); do
    if curl -fsS -m 10 "$API/readyz" 2> /dev/null; then echo; ready=1; break; fi
    sleep 2
done
[ "${ready:-0}" = 1 ] || stop "$API/readyz does not report that the API is ready"

step "Train an adapter on $CONDITION for $STEPS steps, with probes"
"$PYTHON" -m lorascope.training.train -c configs/train/$CONDITION.yaml --cpu \
    condition=$CONDITION max_steps=$STEPS probes.every_n_steps=50 \
    checkpoint_dir="outputs/checkpoints/demo/$(date +%Y%m%d-%H%M%S)" \
    tracking.tracking_uri="$MLF" tracking.experiment_name=lorascope/demo \
    tracking.run_name=demo-$CONDITION tracking.register_name=$ADAPTER \
    2> "$OUT/train.log" | tee "$OUT/train.out" || { tail -n 20 "$OUT/train.log" >&2; exit 1; }
# The command ends with a JSON object. The file with the run's ID is what other tools read.
sed -n '/^{/,$p' "$OUT/train.out" > "$OUT/train.json"
rm "$OUT/train.out"
field() { "$PYTHON" -c "import json, sys; print(json.load(open('$OUT/train.json'))['$1'])"; }
RUN_ID=$(field run_id)
VERSION=$(field registered_version | sed 's/.* //')
echo "$RUN_ID" > "$OUT/run_id.txt"

step "Promote the adapter, and wait until TensorFlow Serving has it"
make promote ADAPTER=$ADAPTER ALIAS=champion VERSION="$VERSION"
served=$(ls outputs/serving/encoder_champion | sort -n | tail -n 1)
for _ in $(seq 60); do
    if curl -fsS -m 10 "$TFS/v1/models/encoder_champion/versions/$served" 2> /dev/null \
        | grep -q AVAILABLE; then available=1; break; fi
    sleep 1
done
[ "${available:-0}" = 1 ] || stop "TensorFlow Serving does not serve version $served"
echo "TensorFlow Serving serves encoder_champion version $served"

# Not earlier: its probes need an adapter in MLflow, and a new store has none before the training.
step "Run the smoke test"
bash scripts/smoke_test.sh > "$OUT/smoke.log" 2>&1 || { tail -n 30 "$OUT/smoke.log" >&2; exit 1; }
sed -n '/^==> summary/,$p' "$OUT/smoke.log"

step "Ask the analysis API what the adapter changed"
# ask FILE PATH [JSON]   saves the answer
ask() { curl -fsS -m 600 -o "$OUT/$1" "$API$2" ${3:+-H 'Content-Type: application/json' -d "$3"}; }
this="{\"name\": \"$ADAPTER\", \"version\": \"$VERSION\"}"
ask cka.json /probes/cka \
    "{\"adapter_a\": $this, \"adapter_b\": null, \"condition\": {\"name\": \"$CONDITION\"}}"
ask run_probes.json "/runs/$RUN_ID/probes"
ask adapters.json /adapters
other=$("$PYTHON" -c "
import json
adapters = json.load(open('$OUT/adapters.json'))
names = [a['name'] for a in adapters if a['modality'] == 'eeg' and a['name'] != '$ADAPTER']
print('lorascope-$CONDITION' if 'lorascope-$CONDITION' in names else ''.join(names[:1]))")
if [ -n "$other" ]; then
    ask compare.json /probes/compare "{\"adapter_a\": $this, \"adapter_b\": {\"name\": \"$other\"},
        \"condition\": {\"name\": \"$CONDITION\"}}"
else
    echo "no comparison of two adapters: MLflow has no other one for EEG"
fi
ls "$OUT"

step "Summary"
"$PYTHON" - "$OUT" << 'END'
import json, pathlib, sys

out = pathlib.Path(sys.argv[1])
read = lambda name: json.loads((out / name).read_text())
train, cka, probes = read("train.json"), read("cka.json")["per_layer"], read("run_probes.json")
metrics, lowest = train["metrics"], min(cka, key=cka.get)
print(f"run ID           {train['run_id']}")
print(f"experiment       {train['experiment_name']}")
print(f"adapter          {train['registered_version']}")
print(f"config_hash      {train['config_hash']}")
print(f"validation loss  {metrics['initial_val_loss']:.6f} before, {metrics['val_loss']:.6f} after")
print(f"CKA with the frozen encoder: output {cka['output']:.4f}, lowest {cka[lowest]:.4f} ({lowest})")
for name, points in probes["step_series"].items():
    if name in ("probe/cka/output", "probe/procrustes_relative/output"):
        print(f"{name}:", ", ".join(f"{value:.4f} at step {step}" for step, value in points))
if (out / "compare.json").exists():
    print(read("compare.json")["summary"])
END
echo
echo "MLflow      $MLF"
echo "API         $API/docs"
echo "Prometheus  http://localhost:${PROMETHEUS_PORT:-9090}"
echo "Grafana     http://localhost:${GRAFANA_PORT:-3000} (user admin, password admin)"

if [ "${DEMO_TEARDOWN:-0}" = 1 ]; then
    step "Stop the stack"
    make docker-down
else
    echo
    echo "The stack is still running. Stop it with: make docker-down"
fi
echo "DEMO PASSED after ${SECONDS} s"
