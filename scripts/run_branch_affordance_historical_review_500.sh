#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/branch_affordance_historical_review.py \
  --manifest manifests/v1_all.jsonl \
  --output artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --count 500 \
  --seed 719 \
  "$@"
