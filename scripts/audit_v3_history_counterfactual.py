#!/usr/bin/env python3
"""Frozen V3 counterfactual-history audit on fixed visual clips.

This is a diagnostic, not a deployment evaluator. It keeps every visual clip
fixed and replaces only the causal action-history tensor. It writes one JSON
record per visual clip containing all available variants and a compact summary
with class-flip and Jensen-Shannon statistics versus expert history.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from PIL import Image

from wd2_controller.checkpoint_runtime import build_policy_checkpoint, read_policy_checkpoint
from wd2_controller.data import crop_minimap, image_tensor, read_jsonl
from wd2_controller.parity import parity_action_vector, parity_target
from wd2_controller.train import choose_device


NEUTRAL = [0.0, 0.0, 0.0, 0.0]


def js_divergence(first: list[float], second: list[float]) -> float:
    """Jensen-Shannon divergence in nats for two finite distributions."""
    midpoint = [(a + b) / 2 for a, b in zip(first, second)]
    def kl(distribution: list[float]) -> float:
        return sum(value * math.log(value / middle) for value, middle in zip(distribution, midpoint) if value)
    return (kl(first) + kl(second)) / 2


def action_vector(rows: list[dict], index: int, target_mode: str) -> list[float]:
    if index < 0 or index >= len(rows):
        return list(NEUTRAL)
    return parity_action_vector(rows[index], target_mode)


def expert_history(rows: list[dict], end: int, length: int, target_mode: str, extra_lag: int = 0) -> list[list[float]]:
    """History aligned to each visual observation, optionally delayed further."""
    return [
        action_vector(rows, index - 1 - extra_lag, target_mode)
        for index in range(end - length + 1, end + 1)
    ]


def transform_history(history: list[list[float]], variant: str) -> list[list[float]]:
    if variant == "neutral":
        return [list(NEUTRAL) for _ in history]
    if variant == "repeat_last_expert":
        return [list(history[-1]) for _ in history]
    if variant == "opposite_steer":
        return [[action[0], action[2], action[1], action[3]] for action in history]
    if variant == "pedal_swap":
        return [[action[3], action[1], action[2], action[0]] for action in history]
    raise ValueError(f"unsupported history transform: {variant}")


def matched_end(rows: list[dict], end: int, *, clip_length: int, target_mode: str, min_separation_ns: int, future_steps: int = 4) -> int | None:
    """Find a same-session, action-matched but later-diverging history source."""
    target = parity_target(rows[end], target_mode)
    target_future = parity_target(rows[min(end + future_steps, len(rows) - 1)], target_mode)
    candidates = []
    for candidate in range(clip_length - 1, len(rows) - future_steps):
        if abs(rows[candidate]["frame_receipt_ts_ns"] - rows[end]["frame_receipt_ts_ns"]) < min_separation_ns:
            continue
        if parity_target(rows[candidate], target_mode) != target:
            continue
        if parity_target(rows[candidate + future_steps], target_mode) == target_future:
            continue
        candidates.append(candidate)
    return min(candidates, key=lambda candidate: abs(candidate - end)) if candidates else None


def output_record(outputs: dict[str, torch.Tensor]) -> dict:
    steer_logits = outputs["steer_logits"][0, 0].cpu()
    pedal_logits = outputs["pedal_logits"][0, 0].cpu()
    steering = torch.softmax(steer_logits, -1).tolist()
    pedals = torch.sigmoid(pedal_logits).tolist()
    return {
        "steer_logits": steer_logits.tolist(),
        "steer_probability": steering,
        "pedal_logits": pedal_logits.tolist(),
        "pedal_probability": pedals,
        "action": {
            "steer": int(torch.argmax(steer_logits)) - 1,
            "throttle": pedals[0] >= 0.5,
            "brake_reverse": pedals[1] >= 0.5,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-clips", type=int, default=0, help="0 audits every eligible clip")
    parser.add_argument("--matched-min-separation-ms", type=float, default=3_000.0)
    args = parser.parse_args()
    if args.max_clips < 0 or args.matched_min_separation_ms < 0:
        raise SystemExit("clip count and separation must be non-negative")

    supplied_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    checkpoint = read_policy_checkpoint(args.checkpoint)
    device = choose_device(supplied_config.get("train", {}).get("device", "auto"))
    model, config = build_policy_checkpoint(checkpoint, device, supplied_config)
    data = config["data"]
    target_mode = data.get("target_mode", "event")
    clip_length = int(data["clip_length"])

    sessions: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(args.manifest):
        sessions[row["session_id"]].append(row)
    for rows in sessions.values():
        rows.sort(key=lambda row: row["frame_receipt_ts_ns"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    seen = 0
    coverage: dict[str, int] = defaultdict(int)
    aggregates: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    separation_ns = round(args.matched_min_separation_ms * 1_000_000)
    with args.output.open("w", encoding="utf-8") as handle, torch.no_grad():
        for session_id, rows in sorted(sessions.items()):
            for end in range(clip_length - 1, len(rows)):
                if args.max_clips and seen >= args.max_clips:
                    break
                visual_rows = rows[end - clip_length + 1 : end + 1]
                with_images = []
                with_maps = []
                for row in visual_rows:
                    with Image.open(row["absolute_file"]) as image:
                        with_images.append(image_tensor(image, (data["image_width"], data["image_height"])))
                        with_maps.append(image_tensor(crop_minimap(image, tuple(data["minimap_box"])), (192, 192)))
                scene = torch.stack(with_images).unsqueeze(0).to(device)
                minimap = torch.stack(with_maps).unsqueeze(0).to(device)
                expert = expert_history(rows, end, clip_length, target_mode)
                variants = {
                    "expert": expert,
                    "neutral": transform_history(expert, "neutral"),
                    "repeat_last_expert": transform_history(expert, "repeat_last_expert"),
                    "lag_1": expert_history(rows, end, clip_length, target_mode, extra_lag=1),
                    "lag_2": expert_history(rows, end, clip_length, target_mode, extra_lag=2),
                    "lag_4": expert_history(rows, end, clip_length, target_mode, extra_lag=4),
                    "future_1_diagnostic": [action_vector(rows, index + 1, target_mode) for index in range(end - clip_length + 1, end + 1)],
                    "opposite_steer": transform_history(expert, "opposite_steer"),
                    "pedal_swap": transform_history(expert, "pedal_swap"),
                }
                source_end = matched_end(rows, end, clip_length=clip_length, target_mode=target_mode, min_separation_ns=separation_ns)
                if source_end is not None:
                    variants["same_session_matched"] = expert_history(rows, source_end, clip_length, target_mode)
                outputs = {}
                for name, history in variants.items():
                    prediction, _ = model(scene, minimap, torch.tensor(history, dtype=torch.float32).unsqueeze(0).to(device))
                    outputs[name] = output_record(prediction)
                    coverage[name] += 1
                reference = outputs["expert"]
                comparisons = {}
                for name, result in outputs.items():
                    if name == "expert":
                        continue
                    flip = result["action"]["steer"] != reference["action"]["steer"]
                    steer_js = js_divergence(reference["steer_probability"], result["steer_probability"])
                    comparisons[name] = {"steer_flip": flip, "steer_js": steer_js}
                    aggregates[name]["count"] += 1
                    aggregates[name]["steer_flips"] += int(flip)
                    aggregates[name]["steer_js_sum"] += steer_js
                handle.write(json.dumps({
                    "session_id": session_id,
                    "split_group_id": rows[end].get("split_group_id", session_id),
                    "frame_id": rows[end]["frame_id"],
                    "frame_timestamp_ns": rows[end]["frame_receipt_ts_ns"],
                    "target_action": parity_target(rows[end], target_mode),
                    "matched_source_frame_id": rows[source_end]["frame_id"] if source_end is not None else None,
                    "outputs": outputs,
                    "comparisons_vs_expert": comparisons,
                }) + "\n")
                seen += 1
            if args.max_clips and seen >= args.max_clips:
                break
    summary = {
        "protocol": {"target_mode": target_mode, "clip_length": clip_length, "max_clips": args.max_clips,
                     "matched_min_separation_ms": args.matched_min_separation_ms},
        "clips": seen,
        "variant_coverage": dict(sorted(coverage.items())),
        "vs_expert": {
            name: {"steer_flip_rate": values["steer_flips"] / values["count"],
                   "mean_steer_js": values["steer_js_sum"] / values["count"]}
            for name, values in sorted(aggregates.items())
        },
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": summary}))


if __name__ == "__main__":
    main()
