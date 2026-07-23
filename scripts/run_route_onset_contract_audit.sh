#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/audit_route_onset_contract.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/onset-contract-train.json
