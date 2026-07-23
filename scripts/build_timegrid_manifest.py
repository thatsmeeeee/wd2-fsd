#!/usr/bin/env python3
"""Resample a manifest onto a causal fixed-rate observation grid.

At every grid tick the selected image is the newest frame whose receipt
timestamp is not later than the tick.  The source timestamp and age remain in
the row so time semantics are explicit rather than hidden in frame indices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rate-hz", type=float, default=7.5)
    parser.add_argument("--max-age-ms", type=float, default=100)
    args = parser.parse_args()
    if args.rate_hz <= 0 or args.max_age_ms < 0:
        raise SystemExit("--rate-hz must be positive and --max-age-ms non-negative")

    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line]
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["session_id"], []).append(row)
    period_ns = round(1_000_000_000 / args.rate_hz)
    max_age_ns = round(args.max_age_ms * 1_000_000)
    output_rows: list[dict] = []
    stale_skipped = 0
    for session_id, session_rows in sorted(groups.items()):
        session_rows.sort(key=lambda row: row["frame_receipt_ts_ns"])
        index, frame_id = 0, 0
        tick = session_rows[0]["frame_receipt_ts_ns"]
        end = session_rows[-1]["frame_receipt_ts_ns"]
        while tick <= end:
            while (
                index + 1 < len(session_rows)
                and session_rows[index + 1]["frame_receipt_ts_ns"] <= tick
            ):
                index += 1
            source = session_rows[index]
            age_ns = tick - source["frame_receipt_ts_ns"]
            if age_ns <= max_age_ns:
                row = dict(source)
                row["source_frame_id"] = source["frame_id"]
                row["source_frame_receipt_ts_ns"] = source["frame_receipt_ts_ns"]
                row["observation_timestamp_ns"] = tick
                row["observation_frame_age_ms"] = age_ns / 1_000_000
                row["frame_id"] = frame_id
                row["frame_receipt_ts_ns"] = tick
                output_rows.append(row)
                frame_id += 1
            else:
                stale_skipped += 1
            tick += period_ns
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({
        "rows": len(output_rows),
        "sessions": len(groups),
        "rate_hz": args.rate_hz,
        "max_age_ms": args.max_age_ms,
        "stale_skipped": stale_skipped,
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
