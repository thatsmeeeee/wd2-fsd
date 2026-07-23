#!/usr/bin/env python3
"""Measure local model latency before shadow-mode promotion."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clip-length", type=int, default=12)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        import torch
        from wd2_controller.model import DualStreamPolicy
        from wd2_controller.train import choose_device
    except ImportError as error:
        raise SystemExit("Install the ML environment first.") from error

    device = choose_device("auto")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = checkpoint["config"]["model"]
    model = DualStreamPolicy(**model_config).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    inputs = (
        torch.rand(1, args.clip_length, 3, 216, 384, device=device),
        torch.rand(1, args.clip_length, 3, 192, 192, device=device),
        torch.zeros(1, args.clip_length, model_config.get("action_input_dim", 4), device=device),
    )
    with torch.no_grad():
        for _ in range(10):
            model(*inputs)
        if device.type == "mps":
            torch.mps.synchronize()
        measurements = []
        for _ in range(args.runs):
            start = time.perf_counter_ns()
            model(*inputs)
            if device.type == "mps":
                torch.mps.synchronize()
            measurements.append((time.perf_counter_ns() - start) / 1_000_000)
    result = {
        "device": str(device), "runs": args.runs,
        "p50_ms": round(statistics.median(measurements), 2),
        "p95_ms": round(statistics.quantiles(measurements, n=20)[18], 2),
        "max_ms": round(max(measurements), 2),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
