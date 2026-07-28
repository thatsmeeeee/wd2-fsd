#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/branch_affordance_review.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --hint-labels artifacts/annotations/vision-first-route-hint-500.jsonl \
  --hint-labels artifacts/annotations/vision-first-route-hint-right-targeted-300.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-500.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-right-targeted-250.jsonl \
  --output artifacts/annotations/screen-branch-affordance-temporal-150.jsonl \
  --count 150 \
  --context-steps 15 \
  --seed 701 \
  "$@"
