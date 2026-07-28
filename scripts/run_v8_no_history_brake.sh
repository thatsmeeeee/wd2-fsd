#!/usr/bin/env bash
set -euo pipefail

root="${OUTPUT_ROOT:-artifacts/experiments/v8-no-history-brake-seed23}"
config="configs/experiments/v8_no_history_brake.yaml"
manifest="manifests/v4-development/val-7p5hz.jsonl"

PYTHONPATH=src .venv/bin/python -m wd2_controller.train \
  --config "$config" \
  --train-manifest manifests/v4-development/train-7p5hz.jsonl \
  --val-manifest "$manifest" \
  --output "$root"

for mode in zero gated_self; do
  log="$root/${mode}.jsonl"
  PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
    --manifest "$manifest" \
    --checkpoint "$root/best_safety.pt" \
    --config "$config" \
    --history-mode "$mode" \
    --min-confidence 0.50 \
    --output "$log"
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$log" --action raw_action \
    --output "$root/${mode}.raw.metrics.json"
done

PYTHONPATH=src .venv/bin/python scripts/summarize_policy_candidate.py \
  --zero-history "$root/zero.raw.metrics.json" \
  --gated-self "$root/gated_self.raw.metrics.json" \
  --output "$root/REPORT.json"
