#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/branch_affordance_review.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --hint-labels artifacts/annotations/vision-first-route-hint-500.jsonl \
  --hint-labels artifacts/annotations/vision-first-route-hint-right-targeted-300.jsonl \
  --output artifacts/annotations/screen-branch-affordance-500.jsonl \
  --count 500 \
  --seed 509 \
  "$@"
