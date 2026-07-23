#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/audit_temporal_minimap_route_onsets.py \
  --features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-temporal-onsets-train.json
