#!/usr/bin/env python3
"""Build an unbiased scene-segment review queue before inspecting action onsets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-session", type=int, default=16)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line]
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    cases = []
    for session_id, frames in sorted(by_session.items()):
        frames.sort(key=lambda row: int(row["observation_timestamp_ns"]))
        start, end = int(frames[0]["observation_timestamp_ns"]), int(frames[-1]["observation_timestamp_ns"])
        eligible = [frame for frame in frames if start + 4_000_000_000 <= int(frame["observation_timestamp_ns"]) <= end - 4_000_000_000]
        for number in range(args.per_session):
            frame = eligible[round(number * (len(eligible) - 1) / max(args.per_session - 1, 1))]
            timestamp = int(frame["observation_timestamp_ns"])
            context = [
                {"replay_frame_id": int(other["frame_id"]), "source_frame_id": int(other["source_frame_id"]), "relative_ms": round((int(other["observation_timestamp_ns"]) - timestamp) / 1_000_000), "absolute_file": other["absolute_file"]}
                for other in frames if abs(int(other["observation_timestamp_ns"]) - timestamp) <= 4_000_000_000
            ]
            cases.append({"case_id": f"v9-segment-{len(cases)+1:03d}", "session_id": session_id, "split_group_id": frame["split_group_id"], "route_id": frame.get("route_id"), "direction": "segment", "target_control_timestamp_ns": timestamp, "target_replay_frame_id": int(frame["frame_id"]), "target_source_frame_id": int(frame["source_frame_id"]), "context_frames": context, "card_title": "DRIVING-SEGMENT REVIEW", "card_prompt": "Does this sequence contain a real road turn or junction manoeuvre?", "card_help": "T real turn/junction  ·  L lane keeping  ·  P parking/recovery  ·  U unclear", "card_offsets_ms": [-4000, -2400, -800, 800, 2400, 4000]})
    result = {"status": "prepared_for_human_review", "scope": "development-only segment classification before any onset analysis", "app_title": "WD2 V9 driving-segment review", "app_prompt": "Does this sequence contain a real road turn or junction manoeuvre?", "review_choices": [["real_turn_or_junction", "[T] Real turn / junction", "t"], ["lane_following_or_micro_correction", "[L] Lane keeping", "l"], ["parking_or_recovery", "[P] Parking / recovery", "p"], ["uncertain", "[U] Unclear", "u"]], "selection": {"queue_size": len(cases), "method": "evenly spaced time segments per validation session; no action-event selection"}, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["selection"]))


if __name__ == "__main__":
    main()
