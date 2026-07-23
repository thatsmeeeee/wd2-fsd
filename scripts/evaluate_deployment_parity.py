#!/usr/bin/env python3
"""Replay a manifest with deployment-matched timing and action history.

The output is a per-control-tick audit log.  It deliberately separates
teacher-forced history from autoregressive history and can ablate the visual
inputs without retraining a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import deque
from pathlib import Path

import torch
import yaml
from PIL import Image

from wd2_controller.action_gate import ActionGate, KeyboardAction, action_confidence
from wd2_controller.checkpoint_runtime import build_policy_checkpoint, read_policy_checkpoint
from wd2_controller.data import crop_minimap, image_tensor, read_jsonl
from wd2_controller.parity import parity_action_vector, parity_target
from wd2_controller.train import choose_device


def digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()[:16]


def shuffled_indices(rows: list[dict], seed: int, minimum_separation_ns: int) -> list[int]:
    """Return a deterministic within-session shuffle with no self matches."""
    rng = random.Random(seed)
    result = []
    for index, row in enumerate(rows):
        candidates = [
            candidate
            for candidate, source in enumerate(rows)
            if candidate != index
            and abs(source["frame_receipt_ts_ns"] - row["frame_receipt_ts_ns"])
            >= minimum_separation_ns
        ]
        if not candidates:
            raise SystemExit(
                "Shuffle needs at least one different frame per session at the requested "
                "--shuffle-min-separation-ms"
            )
        result.append(rng.choice(candidates))
    return result


def mask_minimap(scene: torch.Tensor, box: tuple[float, float, float, float]) -> None:
    _, height, width = scene.shape
    left, top, right, bottom = box
    scene[:, int(top * height):int(bottom * height), int(left * width):int(right * width)] = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--history-mode",
        choices=("expert", "zero", "raw_self", "gated_self", "gated_self_expert_seed"),
        required=True,
    )
    parser.add_argument("--scene-mode", choices=("normal", "zero", "shuffle"), default="normal")
    parser.add_argument("--minimap-mode", choices=("normal", "zero", "shuffle"), default="normal")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rate-hz", type=float, default=7.5)
    parser.add_argument("--max-frame-age-ms", type=float, default=100.0)
    parser.add_argument("--scene-minimap-mask", action="store_true")
    parser.add_argument("--shuffle-strategy", choices=("joint", "independent"), default="joint")
    parser.add_argument("--shuffle-min-separation-ms", type=float, default=3_000.0)
    parser.add_argument("--min-confidence", type=float, default=0.85)
    parser.add_argument("--max-steer-hold-ticks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if args.rate_hz <= 0 or args.max_frame_age_ms < 0 or args.shuffle_min_separation_ms < 0:
        raise SystemExit("Timing arguments must be non-negative and --rate-hz must be positive")

    supplied_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = read_policy_checkpoint(args.checkpoint)
    device = choose_device(supplied_config.get("train", {}).get("device", "auto"))
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    data_config = config["data"]
    target_mode = data_config.get("target_mode", "event")
    grouped: dict[str, list[dict]] = {}
    for row in read_jsonl(args.manifest):
        grouped.setdefault(row["session_id"], []).append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    period_ns = round(1_000_000_000 / args.rate_hz)
    max_age_ns = round(args.max_frame_age_ms * 1_000_000)
    shuffle_separation_ns = round(args.shuffle_min_separation_ms * 1_000_000)
    summary = {"target_ticks": 0, "scored_ticks": 0, "warmup_ticks": 0, "stale_skipped": 0,
               "frame_ages_ms": [], "reused_source_ticks": 0, "sessions": {}}
    with args.output.open("w", encoding="utf-8") as output, torch.no_grad():
        for session_number, (session_id, session_rows) in enumerate(sorted(grouped.items())):
            session_rows.sort(key=lambda row: row["frame_receipt_ts_ns"])
            identity_order = list(range(len(session_rows)))
            scene_order = (
                shuffled_indices(session_rows, args.seed + session_number, shuffle_separation_ns)
                if args.scene_mode == "shuffle" else identity_order
            )
            map_order = (
                scene_order if args.shuffle_strategy == "joint" and args.scene_mode == "shuffle"
                else shuffled_indices(session_rows, args.seed + 10_000 + session_number, shuffle_separation_ns)
                if args.minimap_mode == "shuffle" else identity_order
            )
            frames: deque[torch.Tensor] = deque(maxlen=data_config["clip_length"])
            minimaps: deque[torch.Tensor] = deque(maxlen=data_config["clip_length"])
            history: deque[list[float]] = deque(maxlen=data_config["clip_length"])
            applied = [0.0, 0.0, 0.0, 0.0]
            # One causal expert action is injected only while filling the final
            # history slot before the first inference. All later feedback is
            # the policy's post-gate action, so this tests initialization rather
            # than teacher forcing.
            expert_seed_pending = args.history_mode == "gated_self_expert_seed"
            gate = ActionGate(
                min_confidence=args.min_confidence,
                max_steer_hold_ticks=args.max_steer_hold_ticks,
            )
            index = 0
            previous_source_index = None
            session_summary = {"target_ticks": 0, "scored_ticks": 0, "warmup_ticks": 0,
                               "stale_skipped": 0, "frame_ages_ms": [], "reused_source_ticks": 0}
            tick = session_rows[0]["frame_receipt_ts_ns"]
            end = session_rows[-1]["frame_receipt_ts_ns"]
            while tick <= end:
                while (
                    index + 1 < len(session_rows)
                    and session_rows[index + 1]["frame_receipt_ts_ns"] <= tick
                ):
                    index += 1
                target_row = session_rows[index]
                summary["target_ticks"] += 1
                session_summary["target_ticks"] += 1
                frame_age_ns = tick - target_row["frame_receipt_ts_ns"]
                if frame_age_ns > max_age_ns:
                    summary["stale_skipped"] += 1
                    session_summary["stale_skipped"] += 1
                    tick += period_ns
                    continue
                scene_row = session_rows[scene_order[index]] if args.scene_mode == "shuffle" else target_row
                map_row = session_rows[map_order[index]] if args.minimap_mode == "shuffle" else target_row
                with Image.open(scene_row["absolute_file"]) as image:
                    scene = image_tensor(
                        image, (data_config["image_width"], data_config["image_height"])
                    )
                with Image.open(map_row["absolute_file"]) as image:
                    minimap = image_tensor(
                        crop_minimap(image, tuple(data_config["minimap_box"])), (192, 192)
                    )
                if args.scene_mode == "zero":
                    scene.zero_()
                elif args.scene_minimap_mask:
                    mask_minimap(scene, tuple(data_config["minimap_box"]))
                if args.minimap_mode == "zero":
                    minimap.zero_()
                if args.history_mode == "expert":
                    previous = parity_action_vector(session_rows[max(0, index - 1)], target_mode)
                elif args.history_mode == "zero":
                    previous = [0.0, 0.0, 0.0, 0.0]
                elif expert_seed_pending and len(history) == data_config["clip_length"] - 1:
                    previous = parity_action_vector(session_rows[max(0, index - 1)], target_mode)
                    expert_seed_pending = False
                else:
                    previous = applied
                frames.append(scene)
                minimaps.append(minimap)
                history.append(previous)
                summary["frame_ages_ms"].append(frame_age_ns / 1_000_000)
                session_summary["frame_ages_ms"].append(frame_age_ns / 1_000_000)
                if previous_source_index == index:
                    summary["reused_source_ticks"] += 1
                    session_summary["reused_source_ticks"] += 1
                previous_source_index = index
                if len(frames) == data_config["clip_length"]:
                    outputs, _ = model(
                        torch.stack(list(frames)).unsqueeze(0).to(device),
                        torch.stack(list(minimaps)).unsqueeze(0).to(device),
                        torch.tensor(list(history), dtype=torch.float32).unsqueeze(0).to(device),
                    )
                    steer_logits = outputs["steer_logits"][0, 0]
                    pedal_logits = outputs["pedal_logits"][0, 0]
                    steer_probabilities = torch.softmax(steer_logits, -1).cpu().tolist()
                    pedals = torch.sigmoid(pedal_logits).cpu().tolist()
                    confidence = action_confidence(steer_probabilities, pedals)
                    raw = KeyboardAction(
                        int(steer_logits.argmax()) - 1, pedals[0] >= 0.5, pedals[1] >= 0.5
                    )
                    flags = target_row.get("flags", {})
                    frame_valid = not flags.get("duplicate_candidate", False)
                    focused = bool(flags.get("focus_valid", True) and flags.get("window_valid", True))
                    decision = gate.decide(
                        raw,
                        frame_valid=frame_valid,
                        focused=focused,
                        confidence=confidence.minimum,
                    )
                    emitted_action = decision.action if decision.allowed else KeyboardAction()
                    feedback = raw if args.history_mode == "raw_self" else emitted_action
                    applied = [float(feedback.throttle), float(feedback.steer < 0),
                               float(feedback.steer > 0), float(feedback.brake_reverse)]
                    output.write(json.dumps({
                        "session_id": session_id,
                        "split_group_id": target_row.get("split_group_id", session_id),
                        "control_timestamp_ns": tick,
                        "frame_timestamp_ns": target_row["frame_receipt_ts_ns"],
                        "frame_age_ms": frame_age_ns / 1_000_000,
                        "history_mode": args.history_mode,
                        "scene_mode": args.scene_mode,
                        "minimap_mode": args.minimap_mode,
                        "scene_minimap_mask": args.scene_minimap_mask,
                        "shuffle_strategy": args.shuffle_strategy,
                        "shuffle_min_separation_ms": args.shuffle_min_separation_ms,
                        "previous_action": previous,
                        "target_mode": target_mode,
                        "target_action": parity_target(target_row, target_mode),
                        "scene_source_frame_id": scene_row["frame_id"],
                        "minimap_source_frame_id": map_row["frame_id"],
                        "scene_hash": digest(scene),
                        "minimap_hash": digest(minimap),
                        "steer_logits": steer_logits.cpu().tolist(),
                        "steer_softmax": steer_probabilities,
                        "pedal_logits": pedal_logits.cpu().tolist(),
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
                    summary["scored_ticks"] += 1
                    session_summary["scored_ticks"] += 1
                else:
                    summary["warmup_ticks"] += 1
                    session_summary["warmup_ticks"] += 1
                tick += period_ns
            summary["sessions"][session_id] = session_summary
    def quantile(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        return sorted(values)[round((len(values) - 1) * fraction)]
    ages = summary.pop("frame_ages_ms")
    summary["frame_age_ms"] = {"p50": quantile(ages, .50), "p95": quantile(ages, .95), "max": max(ages, default=None)}
    summary["coverage_percent"] = 100 * summary["scored_ticks"] / max(summary["target_ticks"], 1)
    summary["effective_control_hz"] = args.rate_hz
    summary["protocol"] = {"history_mode": args.history_mode, "scene_mode": args.scene_mode,
                           "minimap_mode": args.minimap_mode, "scene_minimap_mask": args.scene_minimap_mask,
                           "shuffle_strategy": args.shuffle_strategy,
                           "shuffle_min_separation_ms": args.shuffle_min_separation_ms,
                           "max_frame_age_ms": args.max_frame_age_ms, "rate_hz": args.rate_hz,
                           "target_mode": target_mode,
                           "min_confidence": args.min_confidence,
                           "max_steer_hold_ticks": args.max_steer_hold_ticks}
    for session_summary in summary["sessions"].values():
        session_ages = session_summary.pop("frame_ages_ms")
        session_summary["frame_age_ms"] = {
            "p50": quantile(session_ages, .50),
            "p95": quantile(session_ages, .95),
            "max": max(session_ages, default=None),
        }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": str(summary_path), **summary}))


if __name__ == "__main__":
    main()
