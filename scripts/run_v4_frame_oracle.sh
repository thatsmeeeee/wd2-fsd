#!/usr/bin/env zsh
set -euo pipefail

# Prepared only: this runner is intentionally not launched automatically.
# The two runs isolate replacing four old frames with four future frames.
for variant in past14 future4; do
  config="configs/experiments/v4_oracle_${variant}.yaml"
  root="${OUTPUT_ROOT_BASE:-artifacts/experiments/v4-frame-oracle}/${variant}-seed23"
  PYTHONPATH=src .venv/bin/python -m wd2_controller.train \
    --config "$config" \
    --train-manifest manifests/v4-development/train-7p5hz.jsonl \
    --val-manifest manifests/v4-development/val-7p5hz.jsonl \
    --output "$root"
  PYTHONPATH=src .venv/bin/python scripts/evaluate_offline_temporal_policy.py \
    --manifest manifests/v4-development/val-7p5hz.jsonl \
    --checkpoint "$root/best_macro_f1.pt" \
    --config "$config" \
    --output "$root/oracle.jsonl"
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$root/oracle.jsonl" --action raw_action --output "$root/oracle.raw.metrics.json" >/dev/null
done
