#!/usr/bin/env python3
"""Prepare a bounded, group-disjoint brake review queue from replay JSONL.

The output contains metadata and timestamps only; it does not alter data or
start collection/training. Cases retain session and route-group provenance so
future labels can be audited without route leakage.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def event_indices(values: list[int], onset: bool) -> list[int]:
    result = []
    for index, value in enumerate(values):
        previous = values[index - 1] if index else 0
        if (not previous and value) if onset else (previous and not value):
            result.append(index)
    return result


def choose_spaced(cases: list[dict], limit: int, separation: int = 12) -> list[dict]:
    chosen: list[dict] = []
    last_by_group: dict[str, int] = {}
    for case in sorted(cases, key=lambda item: (item["split_group_id"], item["session_id"], item["frame_index"])):
        group = case["split_group_id"]
        frame = case["frame_index"]
        if frame - last_by_group.get(group, -10**9) < separation:
            continue
        chosen.append(case)
        last_by_group[group] = frame
        if len(chosen) >= limit:
            break
    return chosen


def prepare(rows: list[dict], limit: int) -> dict:
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    categories: dict[str, list[dict]] = defaultdict(list)
    for session_id, session_rows in by_session.items():
        session_rows.sort(key=lambda row: row["control_timestamp_ns"])
        truth = [int(bool(row["target_action"]["brake_reverse"])) for row in session_rows]
        prediction = [int(bool(row["raw_action"]["brake_reverse"])) for row in session_rows]
        probabilities = [float(row.get("brake_probability", 0.0)) for row in session_rows]
        onsets = set(event_indices(truth, True))
        releases = set(event_indices(truth, False))
        for index, row in enumerate(session_rows):
            base = {
                "case_id": f"{session_id}:{row.get('scene_source_frame_id', index)}",
                "session_id": session_id,
                "split_group_id": row.get("split_group_id", session_id),
                "frame_id": row.get("scene_source_frame_id", index),
                "frame_index": index,
                "control_timestamp_ns": row["control_timestamp_ns"],
                "brake_probability": probabilities[index],
                "target_brake": truth[index],
                "predicted_brake": prediction[index],
                "target_action": row["target_action"],
                "raw_action": row["raw_action"],
                "scene_hash": row.get("scene_hash"),
                "minimap_hash": row.get("minimap_hash"),
                "review_window_ticks": 10,
            }
            if index in onsets:
                categories["brake_onset"].append({**base, "reason": "labeled brake onset"})
            if truth[index] and index not in onsets:
                categories["brake_continuation"].append({**base, "reason": "labeled brake continuation"})
            if index in releases:
                categories["brake_release"].append({**base, "reason": "labeled brake release"})
            if prediction[index] and not truth[index]:
                categories["false_brake"].append({**base, "reason": "predicted brake on non-brake label"})
            if not truth[index] and probabilities[index] >= 0.05:
                categories["near_brake_hard_negative"].append({
                    **base,
                    "reason": "non-brake label with non-trivial brake probability",
                })
        # Keep event provenance available for auditing even when a category is sparse.
    selected = {
        name: choose_spaced(values, limit)
        for name, values in sorted(categories.items())
    }
    return {
        "status": "offline_braking_review_queue",
        "source_rows": len(rows),
        "categories": {name: len(values) for name, values in selected.items()},
        "selection": {
            "max_cases_per_category": limit,
            "minimum_same_group_separation_ticks": 12,
            "scope": "development offline preparation only; no collection, training, holdout, or live authorization",
        },
        "cases": [case for name in sorted(selected) for case in selected[name]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-per-category", type=int, default=120)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line]
    result = prepare(rows, args.limit_per_category)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **result["categories"]}, indent=2))


if __name__ == "__main__":
    main()
