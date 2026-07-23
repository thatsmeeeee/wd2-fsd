#!/usr/bin/env python3
"""Write a compact, selection-safe summary of a completed action-chunk run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    if not rows:
        raise SystemExit("metrics file is empty")
    best = max(rows, key=lambda row: row["steer_macro_f1"])
    values = best["steer_macro_f1_by_horizon"]
    payload = {
        "status": "diagnostic_only",
        "selection": "highest horizon-0 steering macro-F1 on development validation",
        "selected_epoch": best["epoch"],
        "horizon_ticks": len(values),
        "steer_macro_f1_by_horizon": values,
        "mean_steer_macro_f1": sum(values) / len(values),
        "warning": "This measures future action-chunk predictability only; it does not authorize replay or live control.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
