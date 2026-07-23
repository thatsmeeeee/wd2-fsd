#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
LABEL_OFFSET_MS="${LABEL_OFFSET_MS:-0}"
MANIFEST="manifests/v1_all.jsonl"
SPLIT_DIR="splits/v1"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python environment: $PYTHON" >&2
  echo "Create it with: uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'" >&2
  exit 1
fi

mkdir -p manifests "$SPLIT_DIR"
"$PYTHON" scripts/build_manifest.py datasets --output "$MANIFEST" --label-offset-ms "$LABEL_OFFSET_MS" --action-window-ms 100
"$PYTHON" scripts/dataset_report.py "$MANIFEST"
"$PYTHON" scripts/make_splits.py "$MANIFEST" --output-dir "$SPLIT_DIR" --seed 17
"$PYTHON" scripts/evaluate_baselines.py "$SPLIT_DIR/val.jsonl"

echo
echo "Prepared v1 data. Training is intentionally not started."
echo "Start later with: ./scripts/run_v1_training.sh"
