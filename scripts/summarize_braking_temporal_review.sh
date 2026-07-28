#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src .venv/bin/python scripts/summarize_braking_temporal_review.py \
  --queue artifacts/annotations/v8-temporal-braking-review.queue.json \
  --labels artifacts/annotations/v8-temporal-braking-review.jsonl \
  --output artifacts/annotations/v8-temporal-braking-review.summary.json
