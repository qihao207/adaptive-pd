#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PID_FILE="$PROJECT_DIR/logs/nixl_1P_2D/pids"

if [[ ! -f "$PID_FILE" ]]; then
    exit 0
fi

while read -r pid name; do
    [[ -n "${pid:-}" ]] || continue
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
done < "$PID_FILE"

sleep 2

while read -r pid name; do
    [[ -n "${pid:-}" ]] || continue
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
done < "$PID_FILE"

rm -f "$PID_FILE"
echo "Stopped nixl_1P_2D cluster."

