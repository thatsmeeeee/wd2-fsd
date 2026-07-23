#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/probe_vision_route_hint.py \
  --labels artifacts/annotations/vision-first-route-hint-500.jsonl \
  --labels artifacts/annotations/vision-first-route-hint-right-targeted-300.jsonl \
  --features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/vision-first-route-hint-vision-probe-seed23.json \
  --seed 23 \
  --epochs 18 \
  "$@"
