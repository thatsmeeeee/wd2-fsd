#!/usr/bin/env python3
"""Materialise an action-label contract for a route-intent audit.

The route model will never receive these events.  They exist only to define a
future, direction-specific onset target and to make censoring/ambiguous cases
visible before features or a classifier are built.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from wd2_controller.data import read_jsonl


BIN_EDGES_SECONDS = (0.5, 1.5, 3.0, 6.0)


def steer_onsets(session_dir: Path) -> list[tuple[int, str]]:
    """Return genuine non-repeat A/D key-down edges in receipt-time order."""
    result = []
    for event in read_jsonl(session_dir / "key_events.jsonl"):
        if event.get("event") == "down" and not event.get("repeat", False) and event.get("key") in {"A", "D"}:
            result.append((int(event["receipt_ts_ns"]), "left" if event["key"] == "A" else "right"))
    return sorted(result)


def steering_active_at(events: list[dict], timestamp_ns: int) -> bool:
    """Use recorded key state at/before frame time; never infer it from target."""
    state = {"a": False, "d": False}
    for event in events:
        if int(event["receipt_ts_ns"]) > timestamp_ns:
            break
        state.update({key: bool(value) for key, value in event.get("state", {}).items() if key in state})
    return state["a"] or state["d"]


def label_for_frame(
    timestamp_ns: int, onsets: list[tuple[int, str]], *, maximum_seconds: float
) -> tuple[str, str]:
    future = [(time, direction) for time, direction in onsets if time > timestamp_ns]
    if not future or future[0][0] > timestamp_ns + int(maximum_seconds * 1e9):
        return "none", "usable"
    first_time = future[0][0]
    tied_directions = {direction for time, direction in future if time == first_time}
    if len(tied_directions) != 1:
        return "ambiguous", "excluded"
    delta_seconds = (first_time - timestamp_ns) / 1e9
    index = next(index for index, edge in enumerate(BIN_EDGES_SECONDS) if delta_seconds <= edge)
    return f"{next(iter(tied_directions))}@{index}", "usable"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict-history-seconds", type=float, default=1.0)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row.get("valid", True)]
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    cohorts = {"operational": collections.Counter(), "strict_pre_onset": collections.Counter()}
    excluded = collections.Counter()
    per_session = {}
    for session, frames in sorted(by_session.items()):
        frames.sort(key=lambda row: int(row["observation_timestamp_ns"]))
        event_rows = read_jsonl(Path(frames[0]["session_dir"]) / "key_events.jsonl")
        event_rows.sort(key=lambda event: int(event["receipt_ts_ns"]))
        onsets = steer_onsets(Path(frames[0]["session_dir"]))
        session_counts = collections.Counter()
        start_time, end_time = int(frames[0]["observation_timestamp_ns"]), int(frames[-1]["observation_timestamp_ns"])
        for frame in frames:
            timestamp = int(frame["observation_timestamp_ns"])
            if timestamp + int(BIN_EDGES_SECONDS[-1] * 1e9) > end_time:
                excluded["right_censored"] += 1
                continue
            if steering_active_at(event_rows, timestamp):
                excluded["steering_active_now"] += 1
                continue
            label, status = label_for_frame(timestamp, onsets, maximum_seconds=BIN_EDGES_SECONDS[-1])
            if status != "usable":
                excluded[label] += 1
                continue
            cohorts["operational"][label] += 1
            session_counts[label] += 1
            # Strict pre-onset eliminates examples with any recent A/D edge,
            # so route intent is measured before a manoeuvre has begun.
            if not any(timestamp - int(args.strict_history_seconds * 1e9) < time <= timestamp for time, _ in onsets):
                cohorts["strict_pre_onset"][label] += 1
        per_session[session] = {
            "frames": len(frames),
            "key_down_onsets": len(onsets),
            "frame_label_distribution": dict(session_counts),
            "session_time_seconds": (end_time - start_time) / 1e9,
        }
    payload = {
        "status": "label_contract_audit_only",
        "critical_constraint": "A/D events are future evaluation labels only and must never be route-model inputs.",
        "source": "non-repeat A/D down records from per-session key_events.jsonl, aligned by receipt timestamp",
        "classes": ["left@0", "left@1", "left@2", "left@3", "right@0", "right@1", "right@2", "right@3", "none"],
        "time_bins_seconds": [[0.0, 0.5], [0.5, 1.5], [1.5, 3.0], [3.0, 6.0]],
        "operational_cohort": "no A/D currently held; future label is allowed",
        "strict_pre_onset_cohort": f"operational plus no A/D key-down in prior {args.strict_history_seconds:.1f}s",
        "cohort_distribution": {name: dict(counts) for name, counts in cohorts.items()},
        "excluded": dict(excluded),
        "by_session": per_session,
        "next_step": "Use only the strict_pre_onset cohort for the initial temporal-route probe; report operational separately.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
