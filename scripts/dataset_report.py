#!/usr/bin/env python3
"""Summarize a manifest before splitting or training."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    sessions = collections.Counter(row["session_id"] for row in rows)
    actions = collections.Counter()
    invalid = 0
    for row in rows:
        action = row["action"]
        actions.update({
            f"steer={action['steer']}": 1,
            f"throttle={action['throttle']}": 1,
            f"brake_reverse={action['brake_reverse']}": 1,
            f"handbrake={action['handbrake']}": 1,
        })
        invalid += int(not row.get("valid", True))
    print(json.dumps({
        "frames": len(rows),
        "sessions": len(sessions),
        "frames_per_session": dict(sorted(sessions.items())),
        "action_counts": dict(sorted(actions.items())),
        "invalid_rows": invalid,
    }, indent=2))


if __name__ == "__main__":
    main()
