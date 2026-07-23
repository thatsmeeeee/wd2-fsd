#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

manifest="manifests/v4-development/val-7p5hz.jsonl"
config="configs/experiments/v4_parity.yaml"
v3_checkpoint="artifacts/releases/v3-candidate-2026-07-15/model.pt"
history_checkpoint="artifacts/baselines/history-only-v4/best.pt"
: "${GATE_MIN_CONFIDENCE:?Set GATE_MIN_CONFIDENCE explicitly from the calibration protocol}"
: "${PARITY_OUTPUT_ROOT:?Set PARITY_OUTPUT_ROOT to a new audit directory}"
output_root="$PARITY_OUTPUT_ROOT"
mkdir -p "$output_root"

score_log() {
  local log="$1"
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$log" --action raw_action --output "${log%.jsonl}.raw.metrics.json" >/dev/null
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$log" --action post_gate_action --output "${log%.jsonl}.metrics.json" >/dev/null
}

run_history() {
  local mode="$1"
  local name="history-${mode}"
  if [[ ! -s "$output_root/${name}.jsonl" ]]; then
    PYTHONPATH=src .venv/bin/python scripts/evaluate_history_baseline_parity.py \
      --manifest "$manifest" --checkpoint "$history_checkpoint" --config "$config" \
      --history-mode "$mode" --min-confidence "$GATE_MIN_CONFIDENCE" \
      --output "$output_root/${name}.jsonl"
  fi
  score_log "$output_root/${name}.jsonl"
}

run_v3() {
  local name="$1"
  shift
  if [[ ! -s "$output_root/${name}.jsonl" ]]; then
    PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
      --manifest "$manifest" --checkpoint "$v3_checkpoint" --config "$config" \
      --min-confidence "$GATE_MIN_CONFIDENCE" \
      --output "$output_root/${name}.jsonl" "$@"
  fi
  score_log "$output_root/${name}.jsonl"
}

run_history expert
run_history gated_self
run_v3 v0-expert --history-mode expert
run_v3 v1-gated-self --history-mode gated_self
run_v3 v2-joint-shuffle --history-mode gated_self --scene-mode shuffle --minimap-mode shuffle --shuffle-strategy joint
run_v3 v3-scene-shuffle --history-mode gated_self --scene-mode shuffle
run_v3 v4-map-shuffle-masked --history-mode gated_self --minimap-mode shuffle --scene-minimap-mask
run_v3 v5-zero-visual-masked --history-mode gated_self --scene-mode zero --minimap-mode zero --scene-minimap-mask
run_v3 v6-zero-history --history-mode zero

echo "V4 parity suite complete: $output_root"
