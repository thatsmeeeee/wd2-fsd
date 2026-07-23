#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/audit_minimap_ridge_human_geometry.py \
  --features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-features.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-human-geometry.json
