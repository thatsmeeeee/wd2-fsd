#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/route_hint_review.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --human-features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-features.jsonl \
  --train-features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl \
  --previous-labels artifacts/annotations/minimap-route-human-geometry-500-clean.jsonl \
  --output artifacts/annotations/vision-first-route-hint-500.jsonl \
  --count 500 \
  --seed 307 \
  "$@"
