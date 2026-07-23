#!/usr/bin/env zsh
set -euo pipefail

# Cheap causal data audit only. It does not train or invoke a controller.
root="${OUTPUT_ROOT:-artifacts/audits/v6-minimap-route-observability}"

PYTHONPATH=src .venv/bin/python scripts/audit_minimap_route_observability.py \
  --manifest manifests/v4-development/train-7p5hz.jsonl \
  --output "$root/train.json" \
  --contact-sheet "$root/train-contact-sheet.png"

PYTHONPATH=src .venv/bin/python scripts/audit_minimap_route_observability.py \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --output "$root/val.json" \
  --contact-sheet "$root/val-contact-sheet.png"
