#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/paired_route_branch_review.py \
  --queue artifacts/annotations/screen-branch-affordance-temporal-150.queue.json \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/annotations/paired-route-branch-150.jsonl \
  "$@"
