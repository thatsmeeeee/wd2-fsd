#!/usr/bin/env zsh
set -euo pipefail

# The only permitted Phase-C training run. It is a causal, vision-only
# screening baseline: same V4 data/grid/labels as parity, fresh weights and
# no previous-action input. `best_safety.pt` is selected on the development
# validation split using onset/brake-aware metrics before autoregressive replay.
root="${OUTPUT_ROOT:-artifacts/experiments/v4-vision-only-screen-seed23}"
config="configs/experiments/v4_vision_only_screen.yaml"

PYTHONPATH=src .venv/bin/python -m wd2_controller.train \
  --config "$config" \
  --train-manifest manifests/v4-development/train-7p5hz.jsonl \
  --val-manifest manifests/v4-development/val-7p5hz.jsonl \
  --output "$root"

PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --checkpoint "$root/best_safety.pt" \
  --config "$config" \
  --history-mode zero \
  --min-confidence 0.50 \
  --output "$root/vision-only-zero.jsonl"
PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
  "$root/vision-only-zero.jsonl" \
  --action raw_action \
  --output "$root/vision-only-zero.raw.metrics.json" >/dev/null

PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --checkpoint "$root/best_safety.pt" \
  --config "$config" \
  --history-mode gated_self \
  --min-confidence 0.50 \
  --output "$root/gated-self.jsonl"
PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
  "$root/gated-self.jsonl" \
  --action raw_action \
  --output "$root/gated-self.raw.metrics.json" >/dev/null
