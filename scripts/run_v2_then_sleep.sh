#!/usr/bin/env bash
# Run v2 without idle sleep, then put the Mac to sleep after successful train + test.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_DIR="${RUN_DIR:-artifacts/v2-run}"
cd "$ROOT"
mkdir -p "$RUN_DIR"

echo "This run will put the Mac to sleep only after v2 training and test evaluation succeed."
echo "Enter your macOS password once to authorize the final sleep command."
sudo -v

# Keep the sudo authorization valid for a long training run; the trap stops the
# keepalive helper whether the run succeeds, fails, or is interrupted.
( while true; do sudo -n -v; sleep 60; done ) &
SUDO_KEEPALIVE_PID=$!
cleanup() {
  kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

caffeinate -di env RUN_DIR="$RUN_DIR" "$ROOT/scripts/run_v2_training.sh"
sudo pmset sleepnow
