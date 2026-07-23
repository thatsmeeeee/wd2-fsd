#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
LABEL_OFFSET_MS="${LABEL_OFFSET_MS:-0}"
MANIFEST="manifests/v2_all.jsonl"
SPLIT_DIR="splits/v2"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python environment: $PYTHON" >&2
  exit 1
fi

mkdir -p manifests "$SPLIT_DIR"
"$PYTHON" scripts/build_manifest.py datasets --output "$MANIFEST" --label-offset-ms "$LABEL_OFFSET_MS" --action-window-ms 100
"$PYTHON" scripts/dataset_report.py "$MANIFEST"
"$PYTHON" scripts/make_splits.py "$MANIFEST" --output-dir "$SPLIT_DIR" --seed 23
"$PYTHON" scripts/evaluate_baselines.py "$SPLIT_DIR/val.jsonl"

echo "Prepared v2 event-aware data. Training is not started."
