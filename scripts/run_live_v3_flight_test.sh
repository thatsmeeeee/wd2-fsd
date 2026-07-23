#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [GFN_WINDOW_ID]" >&2
  exit 2
fi

target=(--frontmost)
if [[ $# -eq 1 ]]; then
  target=(--window-id "$1")
fi

exec env PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$ROOT/.venv/bin/python" -m wd2_controller.live \
  "${target[@]}" \
  --checkpoint "$ROOT/artifacts/releases/v3-candidate-2026-07-15/model.pt" \
  --config "$ROOT/artifacts/releases/v3-candidate-2026-07-15/resolved_config.yaml" \
  --enable-live \
  --max-seconds 30 \
  --rate-hz 7.5 \
  --min-confidence 0.85
