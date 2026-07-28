#!/usr/bin/env python3
"""Export eligible clean replays into deterministic group-disjoint manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_intervention_manifest import scenario_rows  # noqa: E402
from wd2_controller.intervention_dataset import failure_group_key, stable_split, write_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing scenario_* directories")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        raise SystemExit("--val-fraction must be between 0 and 1")

    rows: list[dict] = []
    groups: dict[str, str] = {}
    invalid: dict[str, list[str]] = {}
    for scenario_dir in sorted(args.root.glob("scenario_*")):
        scenario_rows_value, reasons = scenario_rows(scenario_dir)
        scenario_path = scenario_dir / "scenario.json"
        scenario = json.loads(scenario_path.read_text(encoding="utf-8")) if scenario_path.exists() else {}
        group = failure_group_key(scenario)
        groups[group] = stable_split(group, args.val_fraction)
        for row in scenario_rows_value:
            row["failure_group_key"] = group
            row["split"] = groups[group]
        rows.extend(row for row in scenario_rows_value if row["training_eligible"])
        if reasons:
            invalid[scenario_dir.name] = reasons

    counts = {
        "eligible_rows": len(rows),
        "train_rows": sum(row["split"] == "train" for row in rows),
        "val_rows": sum(row["split"] == "val" for row in rows),
        "groups": len(groups),
        "invalid_scenarios": invalid,
        "scope": "offline manifest export only; no training or live update",
    }
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.output_dir / "train.jsonl", (row for row in rows if row["split"] == "train"))
        write_jsonl(args.output_dir / "val.jsonl", (row for row in rows if row["split"] == "val"))
        (args.output_dir / "groups.json").write_text(
            json.dumps({"groups": groups, **counts}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({"output_dir": str(args.output_dir), **counts}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
