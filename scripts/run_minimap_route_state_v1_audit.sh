#!/usr/bin/env zsh
set -euo pipefail

# Causal geometry audit only. V1 uses the route endpoint nearest minimap centre
# as a vehicle proxy, avoiding an assumed HUD player-marker location.
root="${OUTPUT_ROOT:-artifacts/audits/v6-minimap-route-state-v1}"
for split in train val; do
  PYTHONPATH=src .venv/bin/python scripts/audit_minimap_route_state_v0.py \
    --source-mode endpoint_nearest_center \
    --manifest "manifests/v4-development/${split}-7p5hz.jsonl" \
    --output "$root/${split}.json" \
    --contact-sheet "$root/${split}-contact-sheet.png"
done
