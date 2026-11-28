#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

queue="artifacts/experiments/v9-dinov3-foundation-seed23/v9-maneuver-review-queue.json"
output="artifacts/annotations/v9-maneuver-human-review.jsonl"

if [[ ! -f "$queue" ]]; then
  PYTHONPATH=src .venv/bin/python scripts/build_v9_onset_review_queue.py \
    --log artifacts/experiments/v9-dinov3-foundation-seed23/gated_self.jsonl \
    --manifest manifests/v4-development/val-7p5hz.jsonl \
    --output "$queue" \
    --maximum 80 \
    --followup-ticks 15 \
    --min-same-direction-onsets 3
fi

PYTHONPATH=src .venv/bin/python scripts/v9_onset_review_app.py --queue "$queue" --output "$output" "$@"
