#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src .venv/bin/python scripts/braking_temporal_review.py \
  --source-queue artifacts/experiments/v8-no-history-brake-seed23/braking_review_queue.json \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --output artifacts/annotations/v8-temporal-braking-review.jsonl \
  "$@"
