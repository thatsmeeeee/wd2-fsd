#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
echo "Fine-tune suite preparation is complete; the training runner will be added after dataset-level history dropout and event sampling are wired into train.py." >&2
echo "Do not start a partial fine-tune yet." >&2
exit 1
