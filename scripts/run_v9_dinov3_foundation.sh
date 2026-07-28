#!/usr/bin/env bash
set -euo pipefail

root="${OUTPUT_ROOT:-artifacts/experiments/v9-dinov3-foundation-seed23}"
config="configs/experiments/v9_dinov3_foundation.yaml"
manifest="manifests/v4-development/val-7p5hz.jsonl"
model_root="artifacts/pretrained/foundation"

if [[ ! -f "$model_root/MODEL_LOCK.json" || ! -f "$model_root/dinov3-convnext-tiny/model.safetensors" ]]; then
  echo "missing DINOv3 weights: accept the Hugging Face terms, run .venv/bin/hf auth login, then ./scripts/prepare_perception_models.sh --models dino" >&2
  exit 2
fi

export HF_HOME="$PWD/$model_root/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PYTHONPATH=src .venv/bin/python scripts/verify_foundation_models.py
PYTHONPATH=src .venv/bin/python scripts/smoke_dinov3_policy.py --config "$config"

PYTHONPATH=src .venv/bin/python -m wd2_controller.train \
  --config "$config" \
  --train-manifest manifests/v4-development/train-7p5hz.jsonl \
  --val-manifest "$manifest" \
  --output "$root"

for mode in zero gated_self; do
  log="$root/${mode}.jsonl"
  PYTHONPATH=src .venv/bin/python scripts/evaluate_deployment_parity.py \
    --manifest "$manifest" \
    --checkpoint "$root/best_safety.pt" \
    --config "$config" \
    --history-mode "$mode" \
    --min-confidence 0.50 \
    --output "$log"
  PYTHONPATH=src .venv/bin/python scripts/score_deployment_parity.py \
    "$log" --action raw_action \
    --output "$root/${mode}.raw.metrics.json"
done

PYTHONPATH=src .venv/bin/python scripts/summarize_policy_candidate.py \
  --zero-history "$root/zero.raw.metrics.json" \
  --gated-self "$root/gated_self.raw.metrics.json" \
  --output "$root/REPORT.json"
