#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PID_FILE="$PROJECT_DIR/logs/nixl_adaptive/pids"

if [[ -f "$PID_FILE" ]]; then
    gw_pid="$(awk -F= '/^gateway=/{print $2}' "$PID_FILE" || true)"
    if [[ -n "${gw_pid:-}" ]]; then
        kill -TERM -- "-$gw_pid" 2>/dev/null || kill -TERM "$gw_pid" 2>/dev/null || true
        sleep 1
        kill -KILL -- "-$gw_pid" 2>/dev/null || kill -KILL "$gw_pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
fi

bash "$SCRIPT_DIR/stop_nixl_1P_2D.sh" >/dev/null 2>&1 || true
echo "Stopped nixl_adaptive gateway and cluster."

