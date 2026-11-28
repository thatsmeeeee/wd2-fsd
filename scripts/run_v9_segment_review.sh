#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
queue="artifacts/experiments/v9-dinov3-foundation-seed23/v9-segment-review-queue.json"
[[ -f "$queue" ]] || PYTHONPATH=src .venv/bin/python scripts/build_v9_segment_review_queue.py --manifest manifests/v4-development/val-7p5hz.jsonl --output "$queue"
PYTHONPATH=src .venv/bin/python scripts/v9_onset_review_app.py --queue "$queue" --output artifacts/annotations/v9-segment-human-review.jsonl "$@"
