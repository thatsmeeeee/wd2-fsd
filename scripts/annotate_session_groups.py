#!/usr/bin/env python3
"""Assign immutable route/run metadata to ordered recorder sessions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def atomic_json_write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions", nargs="+", type=Path, help="Ordered session directories")
    parser.add_argument("--pair-size", type=int, default=2)
    parser.add_argument("--route-prefix", default="v4-route")
    parser.add_argument("--run-prefix", default="development")
    args = parser.parse_args()
    if args.pair_size < 1 or len(args.sessions) % args.pair_size:
        raise SystemExit("Session count must be divisible by a positive --pair-size")
    for session_index, session in enumerate(args.sessions):
        metadata_path = session / "session.json"
        if not metadata_path.exists():
            raise SystemExit(f"Missing session metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("route_id") or metadata.get("recording_run_id"):
            raise SystemExit(f"Refusing to replace existing route/run metadata: {session}")
        route_number = session_index // args.pair_size + 1
        take_number = session_index % args.pair_size + 1
        metadata["source_capture_id"] = metadata.get("source_capture_id") or metadata.get("session_id", session.name)
        metadata["route_id"] = f"{args.route_prefix}-{route_number:02d}"
        metadata["recording_run_id"] = f"{args.run_prefix}-{route_number:02d}-{take_number}"
        atomic_json_write(metadata_path, metadata)
        print(json.dumps({
            "session": str(session),
            "route_id": metadata["route_id"],
            "recording_run_id": metadata["recording_run_id"],
        }))


if __name__ == "__main__":
    main()
