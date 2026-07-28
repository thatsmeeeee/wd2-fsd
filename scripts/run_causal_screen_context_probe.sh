#!/usr/bin/env zsh
set -euo pipefail

root="${OUTPUT_ROOT:-artifacts/audits/v6-temporal-minimap-route}"
PYTHONPATH=src .venv/bin/python scripts/probe_causal_screen_context.py \
  --labels artifacts/annotations/screen-branch-affordance-500.jsonl \
  --labels artifacts/annotations/screen-branch-affordance-historical-500.jsonl \
  --labels artifacts/annotations/screen-branch-affordance-right-targeted-250.jsonl \
  --manifest manifests/v4-development/all.jsonl \
  --manifest manifests/v1_all.jsonl \
  --steps 15 \
  --output "$root/causal-screen-context-probe.json"
