#!/usr/bin/env zsh
set -euo pipefail

# Causal geometry audit only: does not train or execute a controller.
root="${OUTPUT_ROOT:-artifacts/audits/v6-minimap-route-state-v0}"
for split in train val; do
  PYTHONPATH=src .venv/bin/python scripts/audit_minimap_route_state_v0.py \
    --manifest "manifests/v4-development/${split}-7p5hz.jsonl" \
    --output "$root/${split}.json" \
    --contact-sheet "$root/${split}-contact-sheet.png"
done
