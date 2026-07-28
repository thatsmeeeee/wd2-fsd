#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/prepare_random_paired_queue.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-500.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-right-targeted-250.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-temporal-150.jsonl \
  --exclude-labels artifacts/annotations/paired-route-branch-150.jsonl \
  --output artifacts/annotations/paired-route-branch-random-150.queue.json \
  --count 150 \
  --steps 15 \
  --seed 907
PYTHONPATH=src .venv/bin/python scripts/paired_route_branch_review.py \
  --queue artifacts/annotations/paired-route-branch-random-150.queue.json \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/annotations/paired-route-branch-random-150.jsonl \
  "$@"
