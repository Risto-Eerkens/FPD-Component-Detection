#!/usr/bin/env bash
# Opens the FADA operator window (Linux)
PYTHON="${PYTHON:-python3}"
cd "$(dirname "$(readlink -f "$0")")/../.." || exit 1
LOG="$HOME/FADA_operator.log"
exec "$PYTHON" client/run_window.py --start-api >"$LOG" 2>&1
