#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/onset_route_review.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/annotations/onset-route-role-review-120.jsonl \
  --per-stratum 20 \
  --seed 211 \
  "$@"
