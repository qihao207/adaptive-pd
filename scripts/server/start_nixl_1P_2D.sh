#!/usr/bin/env bash
# Three-GPU vLLM V1 (>=0.35) + NixlConnector adaptive PD cluster:
#   GPU0 (:8100, NIXL side-channel :5600) -> Prefill (or kv_both)
#   GPU1 (:8200, NIXL side-channel :5601) -> Decode (or kv_both)
#   GPU2 (:8201, NIXL side-channel :5602) -> Dual-role kv_both (1P_2D <-> 2P_1D)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PPD_CONDA_ENV="${PPD_CONDA_ENV:-$(python -c "import sys; print(sys.prefix)")}"
export PATH="$PPD_CONDA_ENV/bin:/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
source "$SCRIPT_DIR/config.sh"

# Reuse stable client/admin secrets
KEY_DIR="${PPD_KEY_DIR:-$PROJECT_DIR/.secrets}"
umask 077
mkdir -p "$KEY_DIR"
chmod 700 "$KEY_DIR"
for role in client admin; do
    key_file="$KEY_DIR/1P_2D_${role}.key"
    if [[ ! -s "$key_file" ]]; then
        python -c 'import secrets; print(secrets.token_urlsafe(32))' > "$key_file"
        chmod 600 "$key_file"
    fi
done
export PPD_API_KEYS="${PPD_API_KEYS:-$(<"$KEY_DIR/1P_2D_client.key")}"
export PPD_ADMIN_API_KEY="${PPD_ADMIN_API_KEY:-$(<"$KEY_DIR/1P_2D_admin.key")}"
export PPD_LOCAL_BACKEND_HTTP=1
export PPD_SERVED_MODEL_NAME="${PPD_SERVED_MODEL_NAME:-$MODEL_PATH}"
export PPD_KV_CONNECTOR="nixl"
export PPD_DUAL_ROLE_GPU2="${PPD_DUAL_ROLE_GPU2:-1}"
export PPD_NIXL_PREFILL_ENDPOINTS="${PPD_NIXL_PREFILL_ENDPOINTS:-127.0.0.1:8100,127.0.0.1:8201}"
export PPD_NIXL_DECODE_ENDPOINTS="${PPD_NIXL_DECODE_ENDPOINTS:-127.0.0.1:8200,127.0.0.1:8201}"
export PPD_PROXY_KEEPALIVE_TIMEOUT="${PPD_PROXY_KEEPALIVE_TIMEOUT:-2.5}"
export PPD_BACKEND_MAX_RETRIES="${PPD_BACKEND_MAX_RETRIES:-2}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
PPD_KV_CACHE_DTYPE="${PPD_KV_CACHE_DTYPE:-fp8}"
PPD_KV_EVENTS_ENABLED="${PPD_KV_EVENTS_ENABLED:-1}"
# Single-node PCIe UCX transports; override with e.g. rc,cuda_copy,cuda_ipc for IB/RDMA clusters
export UCX_TLS="${UCX_TLS:-cuda_ipc,cuda_copy,sm,tcp}"
export UCX_NET_DEVICES="${UCX_NET_DEVICES:-lo}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"

LOG_DIR="$PROJECT_DIR/logs/nixl_1P_2D"
PID_FILE="$LOG_DIR/pids"
mkdir -p "$LOG_DIR"

if [[ -s "$PID_FILE" ]]; then
    echo "Existing PID file: $PID_FILE. Stop that instance first." >&2
    exit 1
fi

mapfile -t GPU_MEMORY < <(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits)
if (( ${#GPU_MEMORY[@]} < 3 )); then
    echo "Three GPUs are required." >&2
    exit 1
fi
for gpu in 0 1 2; do
    IFS=, read -r free total <<< "${GPU_MEMORY[gpu]}"
    required=$(awk -v total="$total" -v util="$GPU_MEMORY_UTILIZATION" \
        'BEGIN { printf "%.0f", total * util + 2048 }')
    if (( free < required )); then
        echo "GPU$gpu has ${free} MiB free; need about ${required} MiB for this vLLM instance." >&2
        exit 1
    fi
done

python - <<'PY'
import socket
for port in (8100, 8200, 8201, 10001, 5600, 5601, 5602):
    with socket.socket() as sock:
        sock.settimeout(0.2)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"Port {port} is already in use")
PY

kv_args=()
case "$PPD_KV_CACHE_DTYPE" in
    auto|bf16) ;;
    *) kv_args=(--kv-cache-dtype "$PPD_KV_CACHE_DTYPE") ;;
esac
PPD_BLOCK_SIZE="${PPD_BLOCK_SIZE:-32}"
if [[ -n "${PPD_BLOCK_SIZE:-}" ]]; then
    kv_args+=(--block-size "$PPD_BLOCK_SIZE")
fi
export PPD_DECODE_KV_DTYPES="${PPD_DECODE_KV_DTYPES:-8200:${PPD_KV_CACHE_DTYPE},8201:${PPD_KV_CACHE_DTYPE}}"
export PPD_DECODE_KV_DTYPES_BY_PORT="${PPD_DECODE_KV_DTYPES_BY_PORT:-$PPD_DECODE_KV_DTYPES}"

prefill_kv_ev_args=()
decode1_kv_ev_args=()
decode2_kv_ev_args=()
if [[ "$PPD_KV_EVENTS_ENABLED" == "1" ]]; then
    prefill_kv_ev_args=(--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://127.0.0.1:5557","replay_endpoint":"tcp://127.0.0.1:5558","topic":"kv-events"}')
    decode1_kv_ev_args=(--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://127.0.0.1:5559","replay_endpoint":"tcp://127.0.0.1:5560","topic":"kv-events"}')
    decode2_kv_ev_args=(--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://127.0.0.1:5561","replay_endpoint":"tcp://127.0.0.1:5562","topic":"kv-events"}')
    export PPD_KV_EVENT_ENDPOINTS="127.0.0.1:8100=tcp://127.0.0.1:5557|tcp://127.0.0.1:5558,127.0.0.1:8200=tcp://127.0.0.1:5559|tcp://127.0.0.1:5560,127.0.0.1:8201=tcp://127.0.0.1:5561|tcp://127.0.0.1:5562"
    export PPD_TOKENIZER_PATH="${PPD_TOKENIZER_PATH:-$MODEL_PATH}"
fi

export PPD_NIXL_CONNECTOR="${PPD_NIXL_CONNECTOR:-NixlConnector}"
export PPD_NIXL_NUM_THREADS="${PPD_NIXL_NUM_THREADS:-8}"
export PPD_NIXL_UCX_NUM_WORKERS="${PPD_NIXL_UCX_NUM_WORKERS:-4}"
# Bottleneck 1 fix: block-outermost KV layout (BLHNC) + homogeneous TP=1 whole-row NIXL transfer
# merges all 32 layer slices of each KV block into 1 contiguous 1.125 MiB P2P region (32x fewer P2P calls).
export VLLM_KV_CACHE_LAYOUT="${VLLM_KV_CACHE_LAYOUT:-BLHNC}"
export PPD_NIXL_PACKED_ROW_XFER="${PPD_NIXL_PACKED_ROW_XFER:-1}"
NIXL_KV_CFG=$(python - <<'PYCFG'
import json, os
extra = {
    "backends": ["UCX"],
    "num_threads": int(os.environ.get("PPD_NIXL_NUM_THREADS", "4")),
}
ucx_workers = int(os.environ.get("PPD_NIXL_UCX_NUM_WORKERS", "1"))
if ucx_workers > 1:
    extra["ucx_backend_params"] = {"num_workers": str(ucx_workers)}
cfg = {
    "kv_connector": os.environ.get("PPD_NIXL_CONNECTOR", "NixlConnector"),
    "kv_role": "kv_both",
    "kv_connector_extra_config": extra,
}
print(json.dumps(cfg, separators=(",", ":")))
PYCFG
)

start_group() {
    local name="$1"
    shift
    setsid "$@" > "$LOG_DIR/$name.log" 2>&1 &
    echo "$! $name" >> "$PID_FILE"
}

trap '"$SCRIPT_DIR/stop_nixl_1P_2D.sh" >/dev/null 2>&1 || true' ERR

if [[ "${PPD_SKIP_PROXY:-0}" != "1" ]]; then
    start_group proxy python "$PROJECT_DIR/ppd/comprehensive_proxy.py" \
        --config "${PPD_INITIAL_TOPOLOGY:-1P_2D}" --host 127.0.0.1 --http-port 10001 --zmq-port 30001
fi

start_group prefill0 env CUDA_VISIBLE_DEVICES=0 \
    VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
    vllm serve "$MODEL_PATH" \
    --host 127.0.0.1 --port 8100 --served-model-name "$PPD_SERVED_MODEL_NAME" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --disable-log-requests --enable-prefix-caching \
    "${kv_args[@]}" "${prefill_kv_ev_args[@]}" \
    --kv-transfer-config "$NIXL_KV_CFG"

start_group decode1 env CUDA_VISIBLE_DEVICES=1 \
    VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
    vllm serve "$MODEL_PATH" \
    --host 127.0.0.1 --port 8200 --served-model-name "$PPD_SERVED_MODEL_NAME" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --disable-log-requests --enable-prefix-caching --enable-prompt-tokens-details \
    "${kv_args[@]}" "${decode1_kv_ev_args[@]}" \
    --kv-transfer-config "$NIXL_KV_CFG"

start_group decode2 env CUDA_VISIBLE_DEVICES=2 \
    VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 VLLM_NIXL_SIDE_CHANNEL_PORT=5602 \
    vllm serve "$MODEL_PATH" \
    --host 127.0.0.1 --port 8201 --served-model-name "$PPD_SERVED_MODEL_NAME" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --disable-log-requests --enable-prefix-caching --enable-prompt-tokens-details \
    "${kv_args[@]}" "${decode2_kv_ev_args[@]}" \
    --kv-transfer-config "$NIXL_KV_CFG"

for port in 8100 8200 8201; do
    ready=0
    for ((attempt=0; attempt<240; attempt++)); do
        if curl -fsS "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 2
    done
    if (( ! ready )); then
        echo "Port $port did not become ready; see $LOG_DIR" >&2
        false
    fi
done

if [[ "${PPD_SKIP_PROXY:-0}" != "1" ]]; then
    for ((attempt=0; attempt<15; attempt++)); do
        if curl -fsS http://127.0.0.1:10001/ready; then
            echo
            break
        fi
        if (( attempt == 14 )); then
            echo "Proxy did not become ready; see $LOG_DIR" >&2
            false
        fi
        sleep 2
    done
fi

echo "vLLM V1 + NixlConnector 1P_2D (dual-role GPU2) is ready. Client key: $KEY_DIR/1P_2D_client.key"
echo "Stop with $SCRIPT_DIR/stop_nixl_1P_2D.sh"
trap - ERR

