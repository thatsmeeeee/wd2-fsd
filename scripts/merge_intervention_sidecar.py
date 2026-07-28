#!/usr/bin/env python3
"""Merge passive Swift recorder labels with a Python policy sidecar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wd2_controller.intervention_bridge import merge_session, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--policy-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pre-takeover-seconds", type=float, default=8.0)
    parser.add_argument("--correction-seconds", type=float, default=2.0)
    parser.add_argument("--max-alignment-ms", type=float, default=250.0)
    args = parser.parse_args()
    result = merge_session(
        args.session_dir,
        args.policy_log,
        pre_takeover_seconds=args.pre_takeover_seconds,
        correction_seconds=args.correction_seconds,
        max_alignment_ms=args.max_alignment_ms,
    )
    output = args.output
    if output.suffix == ".jsonl":
        write_jsonl(output, result["rows"])
        result = {**result, "rows": None, "output": str(output)}
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
