#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/audit_route_hint_human_labels.py \
  --labels artifacts/annotations/vision-first-route-hint-500.jsonl \
  --labels artifacts/annotations/vision-first-route-hint-right-targeted-300.jsonl \
  --features artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/vision-first-route-hint-human-800.json
