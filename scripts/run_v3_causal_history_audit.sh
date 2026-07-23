#!/usr/bin/env zsh
set -euo pipefail

# Frozen Phase-A audit. For a fast static-only smoke run use
# `MAX_CLIPS=50 RUN_SEQUENTIAL=0`. Omit MAX_CLIPS or use 0 for the complete
# development evaluation. This script never writes in the V3 release directory
# and never opens the consumed release holdout.
root="artifacts/audits/v3-causal-history-2026-07-20"
mkdir -p "$root"

PYTHONPATH=src .venv/bin/python scripts/audit_v3_history_counterfactual.py \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --checkpoint artifacts/releases/v3-candidate-2026-07-15/model.pt \
  --config configs/experiments/v4_parity.yaml \
  --output "$root/counterfactual.jsonl" \
  --max-clips "${MAX_CLIPS:-0}"
PYTHONPATH=src .venv/bin/python scripts/score_causal_history_audit.py \
  --audit "$root/counterfactual.jsonl" \
  --manifest manifests/v4-development/val-7p5hz.jsonl \
  --output "$root/counterfactual.conditional.metrics.json" >/dev/null

# Existing deployment replay supplies the sequential variants required by the
# plan. Run them in a distinct directory so the outputs cannot be mistaken for
# a promoted parity suite.
if [[ "${RUN_SEQUENTIAL:-1}" == "1" ]]; then
  for mode in gated_self gated_self_expert_seed zero; do
    PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
      --manifest manifests/v4-development/val-7p5hz.jsonl \
      --checkpoint artifacts/releases/v3-candidate-2026-07-15/model.pt \
      --config configs/experiments/v4_parity.yaml \
      --history-mode "$mode" \
      --min-confidence 0.50 \
      --output "$root/${mode}.jsonl"
    PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
      "$root/${mode}.jsonl" --action raw_action \
      --output "$root/${mode}.raw.metrics.json" >/dev/null
  done
fi
