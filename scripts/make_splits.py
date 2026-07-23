#!/usr/bin/env python3
"""Split a manifest by whole session, never by neighboring frames."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ratios", nargs=3, type=float, default=(0.70, 0.15, 0.15))
    args = parser.parse_args()
    if abs(sum(args.ratios) - 1.0) > 1e-6:
        raise SystemExit("--ratios must sum to 1")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    groups = sorted({row.get("split_group_id", row["session_id"]) for row in rows})
    random.Random(args.seed).shuffle(groups)
    train_end = round(len(groups) * args.ratios[0])
    val_end = train_end + round(len(groups) * args.ratios[1])
    group = {value: "train" for value in groups[:train_end]}
    group.update({value: "val" for value in groups[train_end:val_end]})
    group.update({value: "test" for value in groups[val_end:]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    handles = {name: (args.output_dir / f"{name}.jsonl").open("w", encoding="utf-8") for name in ("train", "val", "test")}
    counts = {name: 0 for name in handles}
    try:
        for row in rows:
            name = group[row.get("split_group_id", row["session_id"])]
            handles[name].write(json.dumps(row) + "\n")
            counts[name] += 1
    finally:
        for handle in handles.values():
            handle.close()
    print(json.dumps({"sessions": len({row["session_id"] for row in rows}), "split_groups": len(groups), "frames": counts, "groups": group}, indent=2))


if __name__ == "__main__":
    main()
