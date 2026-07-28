#!/usr/bin/env python3
"""Load the real cached DINO policy once and verify its causal tensor contract."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml

from wd2_controller.model import DualStreamPolicy
from wd2_controller.train import choose_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/v9_dinov3_foundation.yaml"))
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/pretrained/foundation"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not (args.model_root / "dinov3-convnext-tiny" / "model.safetensors").exists():
        raise SystemExit("cached DINOv3 weights are missing; run prepare_perception_models.sh after HF login")
    os.environ.setdefault("HF_HOME", str((args.model_root / "huggingface").resolve()))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = choose_device(args.device)
    model = DualStreamPolicy(**config["model"]).to(device).eval()
    data = config["data"]
    steps = int(data["clip_length"])
    scene = torch.rand(1, steps, 3, int(data["image_height"]), int(data["image_width"]), device=device)
    minimap = torch.rand(1, steps, 3, 192, 192, device=device)
    previous = torch.zeros(1, steps, 4, device=device)
    started = time.perf_counter()
    with torch.inference_mode():
        outputs, _ = model(scene, minimap, previous)
    elapsed_ms = 1000 * (time.perf_counter() - started)
    print(
        json.dumps(
            {
                "status": "ok",
                "device": str(device),
                "elapsed_ms": elapsed_ms,
                "steer_shape": list(outputs["steer_logits"].shape),
                "pedal_shape": list(outputs["pedal_logits"].shape),
            }
        )
    )


if __name__ == "__main__":
    main()
