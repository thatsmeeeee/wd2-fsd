#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

manifest="manifests/v4-development/val-7p5hz.jsonl"
config="configs/experiments/v4_parity.yaml"
v3_checkpoint="artifacts/releases/v3-candidate-2026-07-15/model.pt"
history_checkpoint="artifacts/baselines/history-only-v4/best.pt"
output_root="artifacts/parity/gate-calibration-v4"
thresholds=(0.50 0.60 0.70 0.80 0.85)
mkdir -p "$output_root"

score_log() {
  local log="$1"
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$log" --action raw_action --output "${log%.jsonl}.raw.metrics.json" >/dev/null
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$log" --action post_gate_action --output "${log%.jsonl}.metrics.json" >/dev/null
}

# Expert-history inference is threshold-independent. Run it once and replay
# only the deterministic gate for each candidate threshold.
PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
  --manifest "$manifest" --checkpoint "$v3_checkpoint" --config "$config" \
  --history-mode expert --min-confidence 0.0 \
  --output "$output_root/v3-expert-source.jsonl"
PYTHONPATH=src .venv/bin/python scripts/evaluate_history_baseline_parity.py \
  --manifest "$manifest" --checkpoint "$history_checkpoint" --config "$config" \
  --history-mode expert --min-confidence 0.0 \
  --output "$output_root/history-expert-source.jsonl"

for threshold in "${thresholds[@]}"; do
  tag="t${threshold/./}"
  PYTHONPATH=src .venv/bin/python scripts/replay_action_gate.py \
    "$output_root/v3-expert-source.jsonl" --min-confidence "$threshold" \
    --output "$output_root/v3-expert-${tag}.jsonl"
  score_log "$output_root/v3-expert-${tag}.jsonl"

  PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
    --manifest "$manifest" --checkpoint "$v3_checkpoint" --config "$config" \
    --history-mode gated_self --min-confidence "$threshold" \
    --output "$output_root/v3-gated-self-${tag}.jsonl"
  score_log "$output_root/v3-gated-self-${tag}.jsonl"

  PYTHONPATH=src .venv/bin/python scripts/replay_action_gate.py \
    "$output_root/history-expert-source.jsonl" --min-confidence "$threshold" \
    --output "$output_root/history-expert-${tag}.jsonl"
  score_log "$output_root/history-expert-${tag}.jsonl"

  PYTHONPATH=src .venv/bin/python scripts/evaluate_history_baseline_parity.py \
    --manifest "$manifest" --checkpoint "$history_checkpoint" --config "$config" \
    --history-mode gated_self --min-confidence "$threshold" \
    --output "$output_root/history-gated-self-${tag}.jsonl"
  score_log "$output_root/history-gated-self-${tag}.jsonl"
done

PYTHONPATH=src .venv/bin/python scripts/summarize_gate_calibration.py --root "$output_root"
echo "Gate calibration complete: $output_root"
