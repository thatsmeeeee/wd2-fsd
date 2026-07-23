#!/usr/bin/env python3
"""Score a temporal policy whose labelled frame can be inside its input clip.

Used for non-deployable future-frame oracle experiments. It deliberately does
not simulate ActionGate or claim deployment parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from wd2_controller.action_gate import KeyboardAction, action_confidence
from wd2_controller.checkpoint_runtime import build_policy_checkpoint, read_policy_checkpoint
from wd2_controller.data import DrivingClipDataset
from wd2_controller.parity import parity_target
from wd2_controller.train import choose_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    supplied_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = read_policy_checkpoint(args.checkpoint)
    device = choose_device(supplied_config.get("train", {}).get("device", "auto"))
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    data = config["data"]
    target_index = int(data.get("target_index", -1))
    dataset = DrivingClipDataset(
        args.manifest,
        clip_length=data["clip_length"], stride=data.get("stride", 1),
        image_size=(data["image_width"], data["image_height"]),
        minimap_box=tuple(data["minimap_box"]), valid_only=data["valid_only"],
        target_mode=data.get("target_mode", "event"), target_index=target_index,
    )
    loader = DataLoader(dataset, batch_size=config["train"]["batch_size"], shuffle=False,
                        num_workers=config["train"]["num_workers"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    with args.output.open("w", encoding="utf-8") as handle, torch.no_grad():
        for batch in loader:
            outputs, _ = model(batch["scene"].to(device), batch["minimap"].to(device), batch["previous_action"].to(device))
            steer_logits = outputs["steer_logits"][:, 0].cpu()
            pedal_logits = outputs["pedal_logits"][:, 0].cpu()
            for local in range(len(steer_logits)):
                clip = dataset.clips[offset + local]
                row = dataset.target_row(clip)
                steer_probability = torch.softmax(steer_logits[local], -1).tolist()
                pedals = torch.sigmoid(pedal_logits[local]).tolist()
                confidence = action_confidence(steer_probability, pedals)
                action = KeyboardAction(int(steer_logits[local].argmax()) - 1, pedals[0] >= .5, pedals[1] >= .5).normalized()
                previous = batch["previous_action"][local, target_index].tolist()
                handle.write(json.dumps({
                    "session_id": row["session_id"],
                    "split_group_id": row.get("split_group_id", row["session_id"]),
                    "control_timestamp_ns": row["frame_receipt_ts_ns"],
                    "frame_timestamp_ns": row["frame_receipt_ts_ns"],
                    "target_action": parity_target(row, data.get("target_mode", "event")),
                    "previous_action": previous,
                    "raw_action": action.__dict__,
                    "post_gate_action": action.__dict__,
                    "steer_logits": steer_logits[local].tolist(),
                    "pedal_logits": pedal_logits[local].tolist(),
                    "action_confidence": confidence.__dict__ | {"minimum": confidence.minimum},
                    "oracle_target_index": target_index,
                }) + "\n")
            offset += len(steer_logits)
    print(json.dumps({"output": str(args.output), "clips": offset, "target_index": target_index}))


if __name__ == "__main__":
    main()
