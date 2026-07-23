#!/usr/bin/env zsh
set -euo pipefail

# Cache only the two lightweight, planned perception candidates. This script
# downloads weights; it does not install a runtime or run any inference.
root="artifacts/pretrained/perception"
mkdir -p "$root/yolo11n" "$root/depth-anything-v2-small"
mkdir -p "$root/grounding-dino-swint-ogc"

curl --fail --location --continue-at - \
  --output "$root/yolo11n/yolo11n.pt" \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt

for file in config.json preprocessor_config.json model.safetensors; do
  curl --fail --location --continue-at - \
    --output "$root/depth-anything-v2-small/$file" \
    "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/main/$file"
done

# Offline-only, open-vocabulary label/audit model. It is intentionally not a
# runtime dependency of the controller.
curl --fail --location --output "$root/grounding-dino-swint-ogc/groundingdino_swint_ogc.pth.part" \
  "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
mv "$root/grounding-dino-swint-ogc/groundingdino_swint_ogc.pth.part" \
  "$root/grounding-dino-swint-ogc/groundingdino_swint_ogc.pth"
curl --fail --location --output "$root/grounding-dino-swint-ogc/GroundingDINO_SwinT_OGC.py" \
  "https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py"

shasum -a 256 \
  "$root/yolo11n/yolo11n.pt" \
  "$root/depth-anything-v2-small/config.json" \
  "$root/depth-anything-v2-small/preprocessor_config.json" \
  "$root/depth-anything-v2-small/model.safetensors" \
  > "$root/SHA256SUMS"
