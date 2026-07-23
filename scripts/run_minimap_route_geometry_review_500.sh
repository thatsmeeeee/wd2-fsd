#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/minimap_route_review.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/annotations/minimap-route-human-geometry-review-500.jsonl \
  --count 500 \
  --seed 131 \
  "$@"
