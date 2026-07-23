#!/usr/bin/env python3
"""Rewrite target labels in a self-history parity log without rerunning inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wd2_controller.data import action_target, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-mode", choices=("event", "held"), required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise SystemExit("Replay log has no scored control ticks")
    if any(row["history_mode"] not in {"gated_self", "raw_self", "zero"} for row in rows):
        raise SystemExit("Expert-history inference must be rerun because target history changes model inputs")

    manifest_rows = read_jsonl(args.manifest)
    by_control_tick = {
        (row["session_id"], row["frame_receipt_ts_ns"]): row for row in manifest_rows
    }
    rewritten = []
    for row in rows:
        key = (row["session_id"], row["control_timestamp_ns"])
        target_row = by_control_tick.get(key)
        if target_row is None:
            # Visual replay can score a causal source frame on a synthesized
            # tick; in that case its recorded target frame is authoritative.
            key = (row["session_id"], row["frame_timestamp_ns"])
            target_row = by_control_tick.get(key)
        if target_row is None:
            raise SystemExit(f"No manifest target row for {key}")
        updated = dict(row)
        updated["target_mode"] = args.target_mode
        updated["target_action"] = action_target(target_row, args.target_mode)
        rewritten.append(updated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row) + "\n" for row in rewritten), encoding="utf-8"
    )
    source_summary = args.log.with_suffix(".summary.json")
    if source_summary.exists():
        summary = json.loads(source_summary.read_text(encoding="utf-8"))
        summary.setdefault("protocol", {})["target_mode"] = args.target_mode
        args.output.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    print(args.output)


if __name__ == "__main__":
    main()
