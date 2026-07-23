#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/relabel_minimap_arrivals.py \
  --source artifacts/annotations/minimap-route-human-geometry-review-500.jsonl \
  --output artifacts/annotations/minimap-route-human-geometry-review-500-arrival-relabels.jsonl
