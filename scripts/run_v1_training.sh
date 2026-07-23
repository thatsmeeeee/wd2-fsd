#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
RUN_DIR="${RUN_DIR:-artifacts/v1}"

if [[ ! -f splits/v1/train.jsonl || ! -f splits/v1/val.jsonl || ! -f splits/v1/test.jsonl ]]; then
  echo "Missing prepared v1 splits. Run ./scripts/prepare_v1_training.sh first." >&2
  exit 1
fi

PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m wd2_controller.train \
  --config configs/v1.yaml \
  --train-manifest splits/v1/train.jsonl \
  --val-manifest splits/v1/val.jsonl \
  --output "$RUN_DIR"

PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" scripts/evaluate_model.py \
  --checkpoint "$RUN_DIR/best.pt" \
  --manifest splits/v1/test.jsonl \
  --config configs/v1.yaml \
  --output "$RUN_DIR/test_metrics.json"
