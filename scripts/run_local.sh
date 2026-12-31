#!/usr/bin/env bash
# Start N CPU workers + the gateway on this machine (no Docker/K8s needed).
#   bash scripts/run_local.sh 2        then:  python scripts/loadtest.py --url http://127.0.0.1:8080
#   bash scripts/run_local.sh stop
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
if [[ "${1:-}" == "stop" ]]; then pkill -f "^python3? -m loramesh\.(worker|gateway)" || true; exit 0; fi
N=${1:-2}
# Optional preset, e.g. ENV_FILE=configs/laptop-llama-3.2-1b.env bash scripts/run_local.sh 1
if [[ -n "${ENV_FILE:-}" ]]; then set -a; source "$ENV_FILE"; set +a; fi
export MODEL=${MODEL:-artifacts/tiny-llama} ADAPTER_DIR=${ADAPTER_DIR:-artifacts/adapters}
export LORA_TARGETS=${LORA_TARGETS:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}
export LORA_SLOTS=${LORA_SLOTS:-2} MAX_BATCH=${MAX_BATCH:-8} ENABLE_FAULT_INJECTION=1
URLS=()
for i in $(seq 1 "$N"); do
  port=$((8000 + i))
  PORT=$port POD_NAME="worker-$i" nohup python3 -m loramesh.worker > "logs/worker-$i.log" 2>&1 &
  URLS+=("http://127.0.0.1:$port")
done
WORKER_URLS=$(IFS=,; echo "${URLS[*]}") PORT=8080 nohup python3 -m loramesh.gateway > logs/gateway.log 2>&1 &
for _ in $(seq 1 60); do
  curl -sf localhost:8080/readyz >/dev/null && break; sleep 1
done
curl -s localhost:8080/gateway/workers; echo
