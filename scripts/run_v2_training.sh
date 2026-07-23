#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
RUN_DIR="${RUN_DIR:-artifacts/v2}"

if [[ ! -f splits/v2/train.jsonl || ! -f splits/v2/val.jsonl || ! -f splits/v2/test.jsonl ]]; then
  echo "Missing prepared v2 splits. Run ./scripts/prepare_v2_training.sh first." >&2
  exit 1
fi

PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m wd2_controller.train \
  --config configs/v2.yaml \
  --train-manifest splits/v2/train.jsonl \
  --val-manifest splits/v2/val.jsonl \
  --output "$RUN_DIR"

PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" scripts/evaluate_model.py \
  --checkpoint "$RUN_DIR/best.pt" \
  --manifest splits/v2/test.jsonl \
  --config configs/v2.yaml \
  --output "$RUN_DIR/test_metrics.json"
