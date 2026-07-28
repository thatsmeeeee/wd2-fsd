#!/usr/bin/env python3
"""Group intervention scenarios for offline review; never labels or retrains."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from wd2_controller.intervention_dataset import summaries  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing scenario_* directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    groups: dict[str, list[dict]] = defaultdict(list)
    for item in summaries(args.root):
        groups[str(item["group_key"])].append(item)
    result = {
        "scope": "offline prioritization only; no inferred failure labels",
        "groups": [
            {
                "group_key": key,
                "scenario_count": len(items),
                "repeat_mistake_count": sum(bool(item["repeat_mistake"]) for item in items),
                "scenario_ids": [item["scenario_id"] for item in items],
                "timing_profiles": sorted({
                    (item.get("timing_profile") or {}).get("label", "unknown")
                    for item in items
                }),
            }
            for key, items in sorted(groups.items())
        ],
        "scenarios": [item for key in sorted(groups) for item in groups[key]],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "groups": len(result["groups"]), "scenarios": len(result["scenarios"])}, indent=2))


if __name__ == "__main__":
    main()
