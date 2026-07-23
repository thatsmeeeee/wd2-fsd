#!/usr/bin/env python3
"""Create a frame manifest and apply an explicit action-label time offset."""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions", nargs="+", type=Path, help="Session directories or a datasets directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-offset-ms", type=float, default=0.0)
    parser.add_argument("--action-window-ms", type=float, default=100.0,
                        help="Future key-down horizon retained for temporal action-pulse training.")
    parser.add_argument("--include-invalid", action="store_true")
    args = parser.parse_args()
    sessions: list[Path] = []
    for item in args.sessions:
        sessions.extend(sorted(path for path in item.glob("*") if (path / "labels.jsonl").exists()) if item.is_dir() and not (item / "labels.jsonl").exists() else [item])

    offset_ns = int(args.label_offset_ms * 1_000_000)
    rows, skipped = [], 0
    for session in sessions:
        labels = read_jsonl(session / "labels.jsonl")
        if any(label.get("storage") == "hevc" for label in labels):
            raise SystemExit(
                f"{session} is HEVC chunk storage; first run scripts/materialize_hevc_session.py"
            )
        key_events = read_jsonl(session / "key_events.jsonl")
        receipts = [label["frame_receipt_ts_ns"] for label in labels]
        event_receipts = [event["receipt_ts_ns"] for event in key_events]
        metadata = json.loads((session / "session.json").read_text(encoding="utf-8")) if (session / "session.json").exists() else {}
        session_id = metadata.get("session_id", session.name)
        materialized_from = metadata.get("materialized_from_session")
        source_capture_id = metadata.get("source_capture_id") or (
            Path(materialized_from).name if materialized_from else session_id
        )
        route_id = metadata.get("route_id")
        recording_run_id = metadata.get("recording_run_id")
        scenario_id = metadata.get("scenario_id")
        split_group_id = metadata.get("split_group_id") or scenario_id or route_id or source_capture_id
        for label in labels:
            flags = label.get("flags", {})
            valid = bool(flags.get("focus_valid", True) and flags.get("window_valid", True) and not flags.get("duplicate_candidate", False))
            path = session / label["file"]
            if not path.exists() or (not valid and not args.include_invalid):
                skipped += 1
                continue
            target_receipt = label["frame_receipt_ts_ns"] + offset_ns
            target_index = min(max(bisect.bisect_left(receipts, target_receipt), 0), len(labels) - 1)
            target = labels[target_index]
            # Preserve short actions that fall between visual samples. This is
            # intentionally additional metadata; the first baseline continues to
            # train on stable state labels until the action-horizon head is added.
            window_end = target_receipt + int(args.action_window_ms * 1_000_000)
            start_event = bisect.bisect_left(event_receipts, target_receipt)
            end_event = bisect.bisect_right(event_receipts, window_end)
            pulse = {"W": False, "A": False, "S": False, "D": False, "SPACE": False}
            for event in key_events[start_event:end_event]:
                if event.get("event") == "down" and not event.get("repeat", False):
                    pulse[event["key"]] = True
            rows.append({
                "session_id": session_id,
                "source_capture_id": source_capture_id,
                "route_id": route_id,
                "recording_run_id": recording_run_id,
                "scenario_id": scenario_id,
                "split_group_id": split_group_id,
                "session_dir": str(session.resolve()),
                "frame_id": label["frame_id"],
                "file": label["file"],
                "absolute_file": str(path.resolve()),
                "frame_receipt_ts_ns": label["frame_receipt_ts_ns"],
                "label_source_receipt_ts_ns": target["frame_receipt_ts_ns"],
                "action": target["action"],
                "action_pulse_next_window": pulse,
                "action_pulse_window_ms": args.action_window_ms,
                "flags": flags,
                "valid": valid,
                "metadata": {key: metadata.get(key) for key in ("target_fps", "window_title", "capture_width", "capture_height")},
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({"manifest": str(args.output), "rows": len(rows), "skipped": skipped, "label_offset_ms": args.label_offset_ms}))


if __name__ == "__main__":
    main()
