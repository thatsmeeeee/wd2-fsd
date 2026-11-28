#!/usr/bin/env python3
"""Build a balanced human-review queue for V9 missed directional onsets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def onset_events(rows: list[dict], action_key: str) -> list[dict]:
    events = []
    previous = 0
    for index, row in enumerate(rows):
        steer = int(row[action_key]["steer"])
        if previous == 0 and steer != 0:
            events.append({"index": index, "steer": steer})
        previous = steer
    return events


def missed_events(
    rows: list[dict], action_key: str, early_ticks: int, late_ticks: int, followup_ticks: int
) -> list[dict]:
    target = onset_events(rows, "target_action")
    predicted = onset_events(rows, action_key)
    missed = []
    for event in target:
        has_match = any(
            candidate["steer"] == event["steer"]
            and -early_ticks <= candidate["index"] - event["index"] <= late_ticks
            for candidate in predicted
        )
        if not has_match:
            same_direction_count = sum(
                candidate["steer"] == event["steer"]
                and event["index"] <= candidate["index"] <= event["index"] + followup_ticks
                for candidate in target
            )
            missed.append({**event, "same_direction_onsets_next_window": same_direction_count})
    return missed


def balanced_round_robin(candidates: list[dict], maximum: int) -> list[dict]:
    """Select evenly across direction, then session, without ranking by model output."""
    by_direction_session: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for candidate in candidates:
        by_direction_session[candidate["direction"]][candidate["session_id"]].append(candidate)
    selected = []
    directions = sorted(by_direction_session)
    while len(selected) < maximum:
        added = False
        for direction in directions:
            for session_id in sorted(by_direction_session[direction]):
                choices = by_direction_session[direction][session_id]
                if choices and len(selected) < maximum:
                    selected.append(choices.pop(0))
                    added = True
        if not added:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action", choices=("raw_action", "post_gate_action"), default="raw_action")
    parser.add_argument("--maximum", type=int, default=120)
    parser.add_argument("--early-ticks", type=int, default=6)
    parser.add_argument("--late-ticks", type=int, default=12)
    parser.add_argument(
        "--min-same-direction-onsets", type=int, default=0,
        help="keep only events with this many target onsets in the following --followup-ticks window",
    )
    parser.add_argument("--followup-ticks", type=int, default=15)
    parser.add_argument("--context-before-seconds", type=float, default=2.0)
    parser.add_argument("--context-after-seconds", type=float, default=0.8)
    args = parser.parse_args()
    if args.maximum <= 0:
        raise SystemExit("maximum must be positive")

    replay = load_jsonl(args.log)
    manifest = load_jsonl(args.manifest)
    # Deployment replay's scene_source_frame_id is the derived manifest frame ID.
    # The manifest source_frame_id preserves recorder-frame provenance.
    frame_lookup = {(row["session_id"], int(row["frame_id"])): row for row in manifest}
    manifest_by_session: dict[str, list[dict]] = defaultdict(list)
    for row in manifest:
        manifest_by_session[row["session_id"]].append(row)
    for rows in manifest_by_session.values():
        rows.sort(key=lambda row: row["observation_timestamp_ns"])
    replay_by_session: dict[str, list[dict]] = defaultdict(list)
    for row in replay:
        replay_by_session[row["session_id"]].append(row)

    candidates = []
    for session_id, rows in sorted(replay_by_session.items()):
        rows.sort(key=lambda row: row["control_timestamp_ns"])
        for event in missed_events(
            rows, args.action, args.early_ticks, args.late_ticks, args.followup_ticks
        ):
            if event["same_direction_onsets_next_window"] < args.min_same_direction_onsets:
                continue
            row = rows[event["index"]]
            frame_id = int(row["scene_source_frame_id"])
            source = frame_lookup.get((session_id, frame_id))
            if source is None:
                raise SystemExit(f"missing manifest source for {session_id} frame {frame_id}")
            target_timestamp_ns = int(source["observation_timestamp_ns"])
            context_start_ns = target_timestamp_ns - round(args.context_before_seconds * 1_000_000_000)
            context_end_ns = target_timestamp_ns + round(args.context_after_seconds * 1_000_000_000)
            context = [
                {
                    "replay_frame_id": int(context_row["frame_id"]),
                    "source_frame_id": int(context_row["source_frame_id"]),
                    "relative_ms": round(
                        (int(context_row["observation_timestamp_ns"]) - target_timestamp_ns) / 1_000_000
                    ),
                    "absolute_file": context_row["absolute_file"],
                }
                for context_row in manifest_by_session[session_id]
                if context_start_ns <= int(context_row["observation_timestamp_ns"]) <= context_end_ns
            ]
            candidates.append(
                {
                    "session_id": session_id,
                    "split_group_id": row["split_group_id"],
                    "route_id": source.get("route_id"),
                    "direction": "left" if event["steer"] == -1 else "right",
                    "target_control_timestamp_ns": row["control_timestamp_ns"],
                    "target_replay_frame_id": frame_id,
                    "target_source_frame_id": int(source["source_frame_id"]),
                    "same_direction_onsets_next_window": event["same_direction_onsets_next_window"],
                    "target_frame": source["absolute_file"],
                    "context_frames": context,
                    "reason": "no same-direction predicted onset in [-6, +12] replay ticks",
                }
            )

    selected = balanced_round_robin(candidates, args.maximum)
    for number, candidate in enumerate(selected, start=1):
        candidate["case_id"] = f"v9-onset-{number:03d}"
        candidate["review"] = {
            "category": None,
            "confidence": None,
            "notes": None,
        }
    result = {
        "status": "prepared_for_human_review",
        "scope": "development-only error analysis; no new training or live-control authorization",
        "source": {
            "replay_log": str(args.log),
            "manifest": str(args.manifest),
            "action": args.action,
            "miss_definition": "no same-direction predicted onset within [-6, +12] replay ticks",
            "maneuver_filter": {
                "followup_ticks": args.followup_ticks,
                "min_same_direction_onsets": args.min_same_direction_onsets,
            },
            "context": {
                "before_seconds": args.context_before_seconds,
                "after_seconds": args.context_after_seconds,
            },
        },
        "selection": {
            "population_missed_onsets": len(candidates),
            "queue_size": len(selected),
            "method": "round-robin across direction and session; no score-based ranking",
        },
        "cases": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["selection"], indent=2))


if __name__ == "__main__":
    main()
