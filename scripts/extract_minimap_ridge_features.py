#!/usr/bin/env python3
"""Materialise current-frame F2/E1 ridge geometry for a manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_minimap_anchor_ridges import extract, ridge_geometry
from wd2_controller.data import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-every", type=int, default=1000)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row.get("valid", True)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            _, candidates = extract(row["absolute_file"])
            record = {
                "session_id": row["session_id"],
                "route_id": row["route_id"],
                "frame_id": row["frame_id"],
                "observation_timestamp_ns": row["observation_timestamp_ns"],
                "session_dir": row["session_dir"],
                "ridge_geometry": ridge_geometry(candidates),
            }
            handle.write(json.dumps(record) + "\n")
            if args.progress_every and index % args.progress_every == 0:
                print(f"extracted {index}/{len(rows)}", flush=True)
    print(json.dumps({"output": str(args.output), "frames": len(rows)}))


if __name__ == "__main__":
    main()
