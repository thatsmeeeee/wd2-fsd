#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src .venv/bin/python scripts/probe_pretrained_branch_affordance.py \
  --labels artifacts/annotations/screen-branch-affordance-500.jsonl \
  --labels artifacts/annotations/screen-branch-affordance-right-targeted-250.jsonl \
  --labels artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --manifest manifests/v1_all.jsonl \
  --output artifacts/audits/v6-temporal-minimap-route/screen-branch-affordance-frozen-imagenet-all-sessions.json \
  "$@"
