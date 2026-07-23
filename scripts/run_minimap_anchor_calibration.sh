#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/calibrate_minimap_anchor.py \
  --train-manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/anchor-train-only.json
