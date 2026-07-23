#!/usr/bin/env zsh
set -euo pipefail

# Offline diagnostic. It predicts t..t+3 event actions from a causal ten-frame
# image context. It deliberately does not invoke deployment-parity scoring:
# there is no chunk-to-controller contract yet.
root="${OUTPUT_ROOT:-artifacts/experiments/v5-action-chunk-screen-seed23}"
config="configs/experiments/v5_action_chunk_screen.yaml"

PYTHONPATH=src .venv/bin/python -m wd2_controller.train \
  --config "$config" \
  --train-manifest manifests/v4-development/train-7p5hz.jsonl \
  --val-manifest manifests/v4-development/val-7p5hz.jsonl \
  --output "$root"

PYTHONPATH=src .venv/bin/python scripts/summarize_action_chunk_metrics.py \
  "$root/metrics.json" --output "$root/action-chunk-summary.json"
