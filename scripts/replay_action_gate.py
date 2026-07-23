#!/usr/bin/env python3
"""Reapply ActionGate to a parity log whose model inputs do not use gated history."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from wd2_controller.action_gate import ActionGate, KeyboardAction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-confidence", type=float, required=True)
    parser.add_argument("--max-steer-hold-ticks", type=int, default=6)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise SystemExit("Replay log has no scored control ticks")
    if rows[0]["history_mode"] not in {"expert", "zero", "raw_self"}:
        raise SystemExit("A gated_self log must be rerun through the model because gate feedback changes inference")
    if any("gate_inputs" not in row or "action_confidence" not in row for row in rows):
        raise SystemExit("Log predates auditable gate_inputs/action_confidence fields; rerun inference first")

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["session_id"]].append(row)
    rewritten = []
    for session_id, session_rows in sorted(grouped.items()):
        gate = ActionGate(args.min_confidence, args.max_steer_hold_ticks)
        for row in sorted(session_rows, key=lambda item: item["control_timestamp_ns"]):
            proposal = KeyboardAction(**row["raw_action"])
            inputs = row["gate_inputs"]
            confidence = float(row["action_confidence"]["minimum"])
            decision = gate.decide(
                proposal,
                frame_valid=bool(inputs["frame_valid"]),
                focused=bool(inputs["focused"]),
                confidence=confidence,
            )
            updated = dict(row)
            updated["post_gate_action"] = decision.action.__dict__
            updated["gate_inputs"] = {**inputs, "confidence": confidence}
            updated["gate_allowed"] = decision.allowed
            updated["gate_reason"] = decision.reason
            rewritten.append(updated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row) + "\n" for row in rewritten), encoding="utf-8"
    )
    source_summary = args.log.with_suffix(".summary.json")
    if source_summary.exists():
        summary = json.loads(source_summary.read_text(encoding="utf-8"))
        summary.setdefault("protocol", {})["min_confidence"] = args.min_confidence
        summary["protocol"]["max_steer_hold_ticks"] = args.max_steer_hold_ticks
        args.output.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    print(args.output)


if __name__ == "__main__":
    main()
