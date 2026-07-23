#!/usr/bin/env python3
"""Score conditional onset/continuation behaviour in a counterfactual audit."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from wd2_controller.data import read_jsonl
from wd2_controller.parity import parity_target


SLICES = ("steer_onset", "steer_continuation", "steer_release", "straight_continuation")


def macro_f1(truth: list[int], prediction: list[int]) -> float:
    values = []
    for label in (-1, 0, 1):
        tp = sum(actual == label and predicted == label for actual, predicted in zip(truth, prediction))
        fp = sum(actual != label and predicted == label for actual, predicted in zip(truth, prediction))
        fn = sum(actual == label and predicted != label for actual, predicted in zip(truth, prediction))
        values.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(values) / len(values)


def slice_name(previous: dict, current: dict) -> str:
    if current["steer"] and not previous["steer"]:
        return "steer_onset"
    if current["steer"] and previous["steer"]:
        return "steer_continuation"
    if not current["steer"] and previous["steer"]:
        return "steer_release"
    return "straight_continuation"


def previous_targets(manifest: Path, target_mode: str) -> dict[tuple[str, int], dict]:
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(manifest):
        by_session[row["session_id"]].append(row)
    result = {}
    neutral = {"steer": 0, "throttle": 0, "brake_reverse": 0}
    for session_id, rows in by_session.items():
        rows.sort(key=lambda row: row["frame_id"])
        for index, row in enumerate(rows):
            result[(session_id, row["frame_id"])] = parity_target(rows[index - 1], target_mode) if index else neutral
    return result


def score(rows: list[dict], previous: dict[tuple[str, int], dict]) -> dict:
    variants = sorted({name for row in rows for name in row["outputs"]})
    result = {"overall": {}, "slices": {name: {} for name in SLICES}}
    for variant in variants:
        eligible = [row for row in rows if variant in row["outputs"]]
        for name, selected in [("overall", eligible)] + [
            (slice_id, [
                row for row in eligible
                if slice_name(previous[(row["session_id"], row["frame_id"])], row["target_action"]) == slice_id
            ])
            for slice_id in SLICES
        ]:
            if not selected:
                continue
            truth = [int(row["target_action"]["steer"]) for row in selected]
            predicted = [int(row["outputs"][variant]["action"]["steer"]) for row in selected]
            reference = [int(row["outputs"]["expert"]["action"]["steer"]) for row in selected]
            values = {
                "ticks": len(selected),
                "steer_macro_f1": macro_f1(truth, predicted),
                "steer_flip_vs_expert": sum(a != b for a, b in zip(predicted, reference)) / len(selected),
            }
            if name == "overall":
                values.update({
                    "steer_turn_rate": sum(value != 0 for value in predicted) / len(predicted),
                    "throttle_rate": sum(bool(row["outputs"][variant]["action"]["throttle"]) for row in selected) / len(selected),
                    "brake_rate": sum(bool(row["outputs"][variant]["action"]["brake_reverse"]) for row in selected) / len(selected),
                })
                result["overall"][variant] = values
            else:
                result["slices"][name][variant] = values
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-mode", choices=("event", "held"), default="event")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.audit.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise SystemExit("counterfactual audit contains no records")
    result = score(rows, previous_targets(args.manifest, args.target_mode))
    result["protocol"] = {"audit": str(args.audit), "manifest": str(args.manifest), "target_mode": args.target_mode}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "variants": sorted(result["overall"])}))


if __name__ == "__main__":
    main()
