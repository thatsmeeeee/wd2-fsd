#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/extract_minimap_ridge_features.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl
