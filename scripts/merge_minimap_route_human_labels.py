#!/usr/bin/env python3
"""Merge human route-geometry answers with arrival relabels into one JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wd2_controller.data import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--arrival-relabels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = read_jsonl(args.source)
    relabels = read_jsonl(args.arrival_relabels)
    replacement = {row["case_id"]: row["human_route_geometry"] for row in relabels}
    source_by_id = {row["case_id"]: row for row in source}
    unknown = set(replacement) - set(source_by_id)
    invalid = [case_id for case_id in replacement if source_by_id[case_id]["human_route_geometry"] != "uncertain"]
    if unknown or invalid:
        raise SystemExit(f"invalid relabels: unknown={len(unknown)} non_uncertain={len(invalid)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in source:
            merged = dict(row)
            merged["human_route_geometry"] = replacement.get(row["case_id"], row["human_route_geometry"])
            merged["label_source"] = "arrival_relabel" if row["case_id"] in replacement else "initial_review"
            handle.write(json.dumps(merged) + "\n")
    print(json.dumps({"merged": len(source), "relabels_applied": len(replacement), "output": str(args.output)}))


if __name__ == "__main__":
    main()
