"""Offline shadow inference. It never emits keyboard events."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import torch
import yaml

from .action_gate import ActionGate, KeyboardAction, action_confidence
from .checkpoint_runtime import build_policy_checkpoint, read_policy_checkpoint
from .data import action_target, crop_minimap, image_tensor, read_jsonl
from .train import choose_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a recorded session through a model without controlling the game.")
    parser.add_argument("session", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Optional runtime YAML; checkpoint owns model/data settings.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    supplied_config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config else None
    checkpoint = read_policy_checkpoint(args.checkpoint)
    requested_device = (supplied_config or checkpoint["config"]).get("train", {}).get("device", "auto")
    device = choose_device(requested_device)
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    output = args.output or args.session / "diagnostics" / "shadow_predictions.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    labels = read_jsonl(args.session / "labels.jsonl")
    frames = deque(maxlen=config["data"]["clip_length"])
    actions = deque(maxlen=config["data"]["clip_length"])
    previous_action = [0.0, 0.0, 0.0, 0.0]
    gate = ActionGate()
    with output.open("w", encoding="utf-8") as handle, torch.no_grad():
        for label in labels:
            frame_path = args.session / label["file"]
            if not frame_path.exists():
                continue
            from PIL import Image

            with Image.open(frame_path) as image:
                frames.append((
                    image_tensor(image, (config["data"]["image_width"], config["data"]["image_height"])),
                    image_tensor(crop_minimap(image, tuple(config["data"]["minimap_box"])), (192, 192)),
                ))
            action = action_target(label, config["data"].get("target_mode", "event"))
            actions.append(previous_action)
            previous_action = [action["throttle"], action["steer"] < 0, action["steer"] > 0,
                               action["brake_reverse"]]
            if len(frames) < frames.maxlen:
                continue
            scene = torch.stack([item[0] for item in frames]).unsqueeze(0).to(device)
            minimap = torch.stack([item[1] for item in frames]).unsqueeze(0).to(device)
            previous = torch.tensor(list(actions), dtype=torch.float32).unsqueeze(0).to(device)
            # V3 was trained/evaluated on independent rolling clips; do not
            # carry state into a second call that replays nine old frames.
            outputs, _ = model(scene, minimap, previous)
            steer = int(outputs["steer_logits"][0, 0].argmax().item()) - 1
            pedals = torch.sigmoid(outputs["pedal_logits"][0, 0]).cpu().tolist()
            steer_probabilities = torch.softmax(outputs["steer_logits"][0, 0], dim=-1).cpu().tolist()
            confidence = action_confidence(steer_probabilities, pedals)
            proposal = KeyboardAction(steer, pedals[0] >= 0.5, pedals[1] >= 0.5, False)
            flags = label.get("flags", {})
            decision = gate.decide(
                proposal,
                frame_valid=not flags.get("duplicate_candidate", False),
                focused=flags.get("focus_valid", False),
                confidence=confidence.minimum,
            )
            handle.write(json.dumps({
                "frame_id": label["frame_id"], "proposal": proposal.__dict__,
                "confidence": {
                    "steering": confidence.steering,
                    "throttle": confidence.throttle,
                    "brake_reverse": confidence.brake_reverse,
                    "minimum": confidence.minimum,
                },
                "gate": {"action": decision.action.__dict__, "allowed": decision.allowed, "reason": decision.reason},
                "recorded_action": action,
            }) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
