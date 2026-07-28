#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src:scripts .venv/bin/python scripts/prepare_random_paired_queue.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-500.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-right-targeted-250.jsonl \
  --exclude-labels artifacts/annotations/screen-branch-affordance-temporal-150.jsonl \
  --exclude-labels artifacts/annotations/paired-route-branch-150.jsonl \
  --exclude-labels artifacts/annotations/paired-route-branch-random-150.jsonl \
  --exclude-labels artifacts/annotations/paired-route-branch-geometry-300.jsonl \
  --output artifacts/annotations/paired-route-branch-targeted-right-180.queue.json \
  --count 180 \
  --steps 15 \
  --geometry-bucket clockwise \
  --seed 1301
PYTHONPATH=src .venv/bin/python scripts/paired_route_branch_review.py \
  --queue artifacts/annotations/paired-route-branch-targeted-right-180.queue.json \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output artifacts/annotations/paired-route-branch-targeted-right-180.jsonl \
  "$@"
