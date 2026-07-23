#!/usr/bin/env zsh
set -euo pipefail

# Development-only feature-quality probe; no controller training or replay.
root="${OUTPUT_ROOT:-artifacts/audits/v6-minimap-route-intent-probe}"
PYTHONPATH=src .venv/bin/python scripts/probe_minimap_route_intent.py \
  --train-manifest manifests/v4-development/train-7p5hz.jsonl \
  --val-manifest manifests/v4-development/val-7p5hz.jsonl \
  --output "$root/results.json"
