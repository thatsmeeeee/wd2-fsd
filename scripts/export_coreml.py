#!/usr/bin/env python3
"""Prepare a fixed-clip Core ML export for profiling.

The production stateful export is deliberately deferred until a checkpoint has
passed shadow mode. This script produces a reviewable, static-clip artifact and
does not claim that it is the final recurrent deployment form.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-length", type=int, default=12)
    args = parser.parse_args()
    try:
        import coremltools as ct
        import torch
        from wd2_controller.model import DualStreamPolicy
    except ImportError as error:
        raise SystemExit("Install the export extra first: python -m pip install -e '.[export]'") from error

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DualStreamPolicy(**checkpoint["config"]["model"]).eval()
    model.load_state_dict(checkpoint["model"])

    class FirstActionWrapper(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, scene, minimap, previous_action):
            output, _ = self.policy(scene, minimap, previous_action)
            return output["steer_logits"][:, 0], output["pedal_logits"][:, 0], output["risk"]

    wrapper = FirstActionWrapper(model).eval()
    example = (
        torch.rand(1, args.clip_length, 3, 216, 384),
        torch.rand(1, args.clip_length, 3, 192, 192),
        torch.zeros(1, args.clip_length, 5),
    )
    traced = torch.jit.trace(wrapper, example)
    converted = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="scene", shape=example[0].shape),
            ct.TensorType(name="minimap", shape=example[1].shape),
            ct.TensorType(name="previous_action", shape=example[2].shape),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    converted.save(str(args.output))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
