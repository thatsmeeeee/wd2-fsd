#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/audit_minimap_anchor_ridges.py \
  --human-labels artifacts/annotations/minimap-route-human-geometry-500-clean.jsonl \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1.json \
  --features-output artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-features.jsonl \
  --contact-sheet artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-contact-sheet.png
