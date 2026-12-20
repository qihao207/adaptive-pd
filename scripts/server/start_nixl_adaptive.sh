#!/usr/bin/env bash
# Stable :10000 adaptive ingress backed by vLLM V1 (>=0.35) + NixlConnector.
# Defaults to our strongest F_fast production scheduling profile:
#   PathCost + KVBlockIndex + Arrival/P0-Queue Early Trigger + Progressive Migration + EDF + Slow-Decode Deweighting.
# PPD_UNIFIED_GATEWAY=1 (default): single-process one-hop server (comprehensive_proxy + embedded gateway)
#   serving :10000 (and compat :10001) directly over uvloop+httptools without a localhost HTTP hop.
# PPD_UNIFIED_GATEWAY=0: legacy two-process mode (adaptive_gateway :10000 -> comprehensive_proxy :10001).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PPD_CONDA_ENV="${PPD_CONDA_ENV:-$(python -c "import sys; print(sys.prefix)")}"
export PATH="$PPD_CONDA_ENV/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

export MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a trusted local model directory}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
export PPD_KV_CACHE_DTYPE="${PPD_KV_CACHE_DTYPE:-fp8}"
export PPD_KV_EVENTS_ENABLED="${PPD_KV_EVENTS_ENABLED:-1}"
export PPD_KV_CONNECTOR="nixl"
export PPD_DUAL_ROLE_GPU2="1"
export PPD_PATH_COST_ROUTER="${PPD_PATH_COST_ROUTER:-1}"
export PPD_PROGRESSIVE_MIGRATION="${PPD_PROGRESSIVE_MIGRATION:-1}"
export PPD_DEADLINE_SCHED_ENABLED="${PPD_DEADLINE_SCHED_ENABLED:-1}"
export PPD_ADAPTIVE_DECODE_DEWEIGHT="${PPD_ADAPTIVE_DECODE_DEWEIGHT:-1}"
export PPD_PROXY_KEEPALIVE_TIMEOUT="${PPD_PROXY_KEEPALIVE_TIMEOUT:-2.5}"
export PPD_BACKEND_MAX_RETRIES="${PPD_BACKEND_MAX_RETRIES:-2}"
export PPD_UNIFIED_GATEWAY="${PPD_UNIFIED_GATEWAY:-1}"

LOG_DIR="$PROJECT_DIR/logs/nixl_adaptive"
PID_FILE="$LOG_DIR/pids"
mkdir -p "$LOG_DIR"

if [[ -s "$PID_FILE" ]]; then
    echo "NIXL adaptive gateway is already running; stop it first with stop_nixl_adaptive.sh." >&2
    exit 1
fi
if ss -lnt | grep -Eq ':10000[[:space:]]'; then
    echo "Port 10000 is already in use." >&2
    exit 1
fi

common_args=(--tokenizer-path "$MODEL_PATH")
common_args+=(--window-seconds "${ADAPTIVE_WINDOW_SECONDS:-10}")
common_args+=(--min-requests "${ADAPTIVE_MIN_REQUESTS:-16}")
common_args+=(--min-observation-seconds "${ADAPTIVE_MIN_OBSERVATION_SECONDS:-4}")
common_args+=(--cooldown-seconds "${ADAPTIVE_COOLDOWN_SECONDS:-10}")
common_args+=(--poll-seconds "${ADAPTIVE_POLL_SECONDS:-1}")
common_args+=(--max-backend-requests "${ADAPTIVE_MAX_BACKEND_REQUESTS:-256}")
common_args+=(--policy-mode "${ADAPTIVE_POLICY_MODE:-io_ratio}")
common_args+=(--io-ratio-crit "${ADAPTIVE_IO_RATIO_CRIT:-4.8}")
common_args+=(--io-ratio-up "${ADAPTIVE_IO_RATIO_UP:-5.6}")
common_args+=(--io-ratio-down "${ADAPTIVE_IO_RATIO_DOWN:-3.6}")
common_args+=(--min-output-tokens "${ADAPTIVE_MIN_OUTPUT_TOKENS:-1024}")
common_args+=(--dual-role --soft-switch)
if [[ "${ADAPTIVE_ENABLE_SWITCHING:-1}" == "1" ]]; then
    common_args+=(--enable-switching)
fi
if [[ "${ADAPTIVE_PROGRESSIVE_MIGRATION:-1}" == "1" ]]; then
    common_args+=(--progressive-migration)
fi
if [[ "${ADAPTIVE_DEADLINE_SCHED:-1}" == "1" ]]; then
    common_args+=(--deadline-sched)
fi
if [[ "${ADAPTIVE_ARRIVAL_TRIGGER:-1}" == "1" ]]; then
    common_args+=(--arrival-trigger)
    common_args+=(--arrival-window-seconds "${ADAPTIVE_ARRIVAL_WINDOW_SECONDS:-4.0}")
    common_args+=(--prefill-queue-trigger-ms "${ADAPTIVE_PREFILL_QUEUE_TRIGGER_MS:-500.0}")
fi
if [[ -n "${ADAPTIVE_TRACE_LOG:-}" ]]; then
    common_args+=(--trace-log "$ADAPTIVE_TRACE_LOG")
fi

if [[ "$PPD_UNIFIED_GATEWAY" == "1" ]]; then
    PPD_SKIP_PROXY=1 PPD_ADAPTIVE_GATEWAY=1 PPD_INITIAL_TOPOLOGY="${ADAPTIVE_INITIAL_TOPOLOGY:-1P_2D}" \
        bash "$SCRIPT_DIR/start_nixl_1P_2D.sh"
    echo "owned=1" > "$PID_FILE"

    KEY_DIR="${PPD_KEY_DIR:-$PROJECT_DIR/.secrets}"
    export PPD_API_KEYS="${PPD_API_KEYS:-$(<"$KEY_DIR/1P_2D_client.key")}"
    export PPD_ADMIN_API_KEY="${PPD_ADMIN_API_KEY:-$(<"$KEY_DIR/1P_2D_admin.key")}"
    export PPD_LOCAL_BACKEND_HTTP=1
    export PPD_SERVED_MODEL_NAME="${PPD_SERVED_MODEL_NAME:-$MODEL_PATH}"
    export PPD_NIXL_PREFILL_ENDPOINTS="${PPD_NIXL_PREFILL_ENDPOINTS:-127.0.0.1:8100,127.0.0.1:8201}"
    export PPD_NIXL_DECODE_ENDPOINTS="${PPD_NIXL_DECODE_ENDPOINTS:-127.0.0.1:8200,127.0.0.1:8201}"
    export PPD_DECODE_KV_DTYPES="${PPD_DECODE_KV_DTYPES:-8200:${PPD_KV_CACHE_DTYPE},8201:${PPD_KV_CACHE_DTYPE}}"
    export PPD_DECODE_KV_DTYPES_BY_PORT="${PPD_DECODE_KV_DTYPES_BY_PORT:-$PPD_DECODE_KV_DTYPES}"
    if [[ "$PPD_KV_EVENTS_ENABLED" == "1" ]]; then
        export PPD_KV_EVENT_ENDPOINTS="127.0.0.1:8100=tcp://127.0.0.1:5557|tcp://127.0.0.1:5558,127.0.0.1:8200=tcp://127.0.0.1:5559|tcp://127.0.0.1:5560,127.0.0.1:8201=tcp://127.0.0.1:5561|tcp://127.0.0.1:5562"
        export PPD_TOKENIZER_PATH="${PPD_TOKENIZER_PATH:-$MODEL_PATH}"
    fi
    export PPD_ADAPTIVE_GATEWAY=1

    setsid python -u "$PROJECT_DIR/ppd/comprehensive_proxy.py" \
        --config "${ADAPTIVE_INITIAL_TOPOLOGY:-1P_2D}" \
        --host "${ADAPTIVE_HOST:-127.0.0.1}" \
        --http-port 10000 \
        --compat-http-port "${PPD_COMPAT_PROXY_PORT:-10001}" \
        --zmq-port 30001 \
        --enable-adaptive-gateway \
        "${common_args[@]}" \
        > "$LOG_DIR/gateway.log" 2>&1 &
    echo "gateway=$!" >> "$PID_FILE"
else
    PPD_ADAPTIVE_GATEWAY=1 PPD_INITIAL_TOPOLOGY="${ADAPTIVE_INITIAL_TOPOLOGY:-1P_2D}" \
        bash "$SCRIPT_DIR/start_nixl_1P_2D.sh"
    echo "owned=1" > "$PID_FILE"

    setsid python -u "$PROJECT_DIR/ppd/adaptive_gateway.py" \
        --host "${ADAPTIVE_HOST:-127.0.0.1}" \
        --port 10000 \
        --max-retries "${ADAPTIVE_MAX_RETRIES:-2}" \
        "${common_args[@]}" \
        > "$LOG_DIR/gateway.log" 2>&1 &
    echo "gateway=$!" >> "$PID_FILE"
fi

for ((attempt=0; attempt<60; attempt++)); do
    if curl -fsS -m 2 http://127.0.0.1:10000/ready >/dev/null 2>&1; then
        echo "vLLM V1 + NIXL Adaptive Gateway (unified=${PPD_UNIFIED_GATEWAY}) ready on http://${ADAPTIVE_HOST:-127.0.0.1}:10000"
        exit 0
    fi
    sleep 1
done

bash "$SCRIPT_DIR/stop_nixl_adaptive.sh" || true
echo "Gateway did not become ready; inspect $LOG_DIR/gateway.log" >&2
exit 1
