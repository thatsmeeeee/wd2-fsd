#!/usr/bin/env python3
"""Deployment-parity replay for the action-history-only GRU baseline."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import torch
import yaml

from wd2_controller.action_gate import ActionGate, KeyboardAction, action_confidence
from wd2_controller.data import read_jsonl
from wd2_controller.history_model import HistoryOnlyPolicy
from wd2_controller.parity import parity_action_vector, parity_target
from wd2_controller.train import choose_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--history-mode", choices=("expert", "zero", "raw_self", "gated_self"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, default=.85)
    parser.add_argument("--max-steer-hold-ticks", type=int, default=6)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target_mode = config["data"].get("target_mode", "event")
    device = choose_device(config["train"]["device"])
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = HistoryOnlyPolicy(int(checkpoint["hidden_dim"])).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    grouped: dict[str, list[dict]] = {}
    for row in read_jsonl(args.manifest):
        grouped.setdefault(row["session_id"], []).append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output, torch.no_grad():
        for session_id, rows in sorted(grouped.items()):
            rows.sort(key=lambda row: row["frame_receipt_ts_ns"])
            history: deque[list[float]] = deque(maxlen=config["data"]["clip_length"])
            gate = ActionGate(args.min_confidence, args.max_steer_hold_ticks)
            applied = [0.0, 0.0, 0.0, 0.0]
            for index, row in enumerate(rows):
                previous = (
                    parity_action_vector(rows[max(0, index - 1)], target_mode) if args.history_mode == "expert"
                    else [0.0, 0.0, 0.0, 0.0] if args.history_mode == "zero" else applied
                )
                history.append(previous)
                if len(history) < history.maxlen:
                    continue
                steer_logits, pedal_logits = model(
                    torch.tensor(list(history), dtype=torch.float32).unsqueeze(0).to(device)
                )
                steer_probabilities = torch.softmax(steer_logits[0], -1).cpu().tolist()
                pedals = torch.sigmoid(pedal_logits[0]).cpu().tolist()
                confidence = action_confidence(steer_probabilities, pedals)
                raw = KeyboardAction(int(steer_logits[0].argmax()) - 1, pedals[0] >= .5, pedals[1] >= .5)
                flags = row.get("flags", {})
                frame_valid = not flags.get("duplicate_candidate", False)
                focused = bool(flags.get("focus_valid", True) and flags.get("window_valid", True))
                decision = gate.decide(
                    raw,
                    frame_valid=frame_valid,
                    focused=focused,
                    confidence=confidence.minimum,
                )
                feedback = raw if args.history_mode == "raw_self" else decision.action
                applied = [float(feedback.throttle), float(feedback.steer < 0),
                           float(feedback.steer > 0), float(feedback.brake_reverse)]
                output.write(json.dumps({
                    "session_id": session_id,
                    "split_group_id": row.get("split_group_id", session_id),
                    "control_timestamp_ns": row["frame_receipt_ts_ns"],
                    "frame_timestamp_ns": row.get("source_frame_receipt_ts_ns", row["frame_receipt_ts_ns"]),
                    "frame_age_ms": row.get("observation_frame_age_ms", 0.0),
                    "history_mode": args.history_mode,
                    "scene_mode": "not_applicable",
                    "minimap_mode": "not_applicable",
                    "previous_action": previous,
                    "target_mode": target_mode,
                    "target_action": parity_target(row, target_mode),
                    "steer_logits": steer_logits[0].cpu().tolist(),
                    "steer_softmax": steer_probabilities,
                    "pedal_logits": pedal_logits[0].cpu().tolist(),
                    "throttle_probability": pedals[0],
                    "brake_probability": pedals[1],
                    "action_confidence": {
                        "steering": confidence.steering,
                        "throttle": confidence.throttle,
                        "brake_reverse": confidence.brake_reverse,
                        "minimum": confidence.minimum,
                    },
                    "raw_action": raw.__dict__,
                    "post_gate_action": decision.action.__dict__,
                    "gate_inputs": {
                        "frame_valid": frame_valid,
                        "focused": focused,
                        "confidence": confidence.minimum,
                    },
                    "gate_allowed": decision.allowed,
                    "gate_reason": decision.reason,
                }) + "\n")
    summary = {
        "target_ticks": sum(len(rows) for rows in grouped.values()),
        "scored_ticks": sum(max(0, len(rows) - config["data"]["clip_length"] + 1) for rows in grouped.values()),
        "warmup_ticks": sum(min(len(rows), config["data"]["clip_length"] - 1) for rows in grouped.values()),
        "stale_skipped": 0,
        "coverage_percent": 100 * sum(
            max(0, len(rows) - config["data"]["clip_length"] + 1) for rows in grouped.values()
        ) / max(sum(len(rows) for rows in grouped.values()), 1),
        "protocol": {
            "history_mode": args.history_mode,
            "scene_mode": "not_applicable",
            "minimap_mode": "not_applicable",
            "target_mode": target_mode,
            "min_confidence": args.min_confidence,
            "max_steer_hold_ticks": args.max_steer_hold_ticks,
        },
    }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
