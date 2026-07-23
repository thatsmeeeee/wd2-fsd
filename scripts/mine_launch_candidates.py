#!/usr/bin/env python3
"""Mine likely stationary-to-launch transitions from recorder labels.

The game exposes no speedometer signal, so this is an input-based candidate
set, not a claim that every selected clip was physically stationary. A row is
selected only when W becomes pressed after a sustained W/A/S/D-neutral period.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def neutral(action: dict) -> bool:
    return not any(bool(action.get(key, 0)) for key in ("throttle", "brake_reverse", "steer", "handbrake"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Find sustained-neutral -> throttle transitions.")
    parser.add_argument("sessions", type=Path, nargs="*", help="Session directory or datasets directory")
    parser.add_argument("--manifest", type=Path, help="Restrict mining to session directories referenced by a split manifest.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-neutral-ms", type=float, default=750.0)
    parser.add_argument("--context-ms", type=float, default=1500.0)
    parser.add_argument("--kind", choices=("launch", "non_launch"), default="launch")
    parser.add_argument("--future-neutral-ms", type=float, default=1000.0)
    args = parser.parse_args()
    if not args.sessions and not args.manifest:
        parser.error("provide sessions or --manifest")
    sessions = []
    for item in args.sessions:
        sessions.extend(sorted(path for path in item.glob("*") if (path / "labels.jsonl").exists()) if item.is_dir() and not (item / "labels.jsonl").exists() else [item])
    if args.manifest:
        manifest_rows = read_jsonl(args.manifest)
        sessions.extend(Path(value) for value in {row["session_dir"] for row in manifest_rows})
    sessions = sorted(set(sessions))
    minimum_ns = int(args.min_neutral_ms * 1_000_000)
    context_ns = int(args.context_ms * 1_000_000)
    rows = []
    non_launch_rows = []
    for session in sessions:
        labels = read_jsonl(session / "labels.jsonl")
        neutral_start = None
        previous_throttle = False
        for index, label in enumerate(labels):
            action = label["action"]
            timestamp = int(label["frame_receipt_ts_ns"])
            if neutral(action):
                neutral_start = timestamp if neutral_start is None else neutral_start
            elif action["throttle"] and not previous_throttle and neutral_start is not None:
                duration = timestamp - neutral_start
                if duration >= minimum_ns:
                    start_context = next((i for i, row in enumerate(labels) if int(row["frame_receipt_ts_ns"]) >= timestamp - context_ns), 0)
                    rows.append({
                        "session_dir": str(session.resolve()), "session_id": session.name,
                        "launch_frame_id": label["frame_id"], "launch_file": label["file"],
                        "neutral_duration_ms": round(duration / 1_000_000, 1),
                        "context_start_frame_id": labels[start_context]["frame_id"],
                        "frame_receipt_ts_ns": timestamp,
                    })
                neutral_start = None
            else:
                neutral_start = None
            previous_throttle = bool(action["throttle"])
        if args.kind == "non_launch":
            future_ns = int(args.future_neutral_ms * 1_000_000)
            run_start = 0
            for end in range(len(labels) + 1):
                if end < len(labels) and neutral(labels[end]["action"]):
                    continue
                if end > run_start:
                    first, last = labels[run_start], labels[end - 1]
                    if int(last["frame_receipt_ts_ns"]) - int(first["frame_receipt_ts_ns"]) >= minimum_ns + future_ns:
                        target_ns = int(first["frame_receipt_ts_ns"]) + minimum_ns
                        chosen = next(row for row in labels[run_start:end] if int(row["frame_receipt_ts_ns"]) >= target_ns)
                        non_launch_rows.append({"session_dir": str(session.resolve()), "session_id": session.name, "frame_id": chosen["frame_id"], "file": chosen["file"], "frame_receipt_ts_ns": chosen["frame_receipt_ts_ns"]})
                run_start = end + 1
    if args.kind == "non_launch":
        rows = non_launch_rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")
    print(json.dumps({"output": str(args.output), "candidates": len(rows), "min_neutral_ms": args.min_neutral_ms}))


if __name__ == "__main__":
    main()
