#!/usr/bin/env bash
# Keep the Mac awake for the complete resumable suite, then sleep after success.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "This may take well over a day. Completed experiments are skipped when rerun."
echo "The historical v2 benchmark is evaluated only after all tuning stages finish."
echo "Enter your macOS password once to authorize sleep after successful completion."
sudo -v

( while true; do sudo -n -v; sleep 60; done ) &
SUDO_KEEPALIVE_PID=$!
cleanup() {
  kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

caffeinate -di env PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
  "$ROOT/.venv/bin/python" "$ROOT/scripts/run_experiment_suite.py"
sudo pmset sleepnow
