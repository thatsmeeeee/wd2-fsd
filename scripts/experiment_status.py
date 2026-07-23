#!/usr/bin/env python3
"""Compact status view for the staged experiment suite."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path


def readable_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path, default=Path("artifacts/experiments/v3-systematic"))
    args = parser.parse_args()
    status_path = args.run / "suite_status.json"
    processes = subprocess.run(
        ["pgrep", "-fl", "wd2_controller.train"], text=True, capture_output=True
    ).stdout.strip()
    print("trainer_process=" + (processes or "not_running"))
    if not status_path.exists():
        print("suite=not_started")
        return
    status = json.loads(status_path.read_text(encoding="utf-8"))
    print("suite=" + json.dumps(status, sort_keys=True))
    current_run = status.get("run_dir")
    if current_run:
        progress_path = Path(current_run) / "progress.json"
        if progress_path.exists():
            print("current_progress=" + json.dumps(json.loads(progress_path.read_text()), sort_keys=True))
    leaderboard_path = args.run / "leaderboard.csv"
    if leaderboard_path.exists():
        with leaderboard_path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        print(f"completed_experiments={len(rows)}")
        total_runs = int(status.get("total_runs", len(rows)))
        current_fraction = 0.0
        if current_run:
            progress_path = Path(current_run) / "progress.json"
            if progress_path.exists():
                current_fraction = float(json.loads(progress_path.read_text()).get("percent", 0)) / 100
        completed = min(len(rows), total_runs)
        elapsed = 0.0
        for progress_path in args.run.glob("*/*/progress.json"):
            elapsed += float(json.loads(progress_path.read_text()).get("elapsed_seconds", 0))
        work_done = max(completed + current_fraction, 0.001)
        eta = elapsed / work_done * max(total_runs - work_done, 0)
        print(
            f"overall={100 * work_done / total_runs:.1f}% "
            f"run={status.get('run_number')}/{total_runs} "
            f"eta_rough={readable_duration(eta)}"
        )
        for row in rows[:5]:
            print(
                "leader="
                f"{row['stage']}/{row['experiment']} val_f1={row['val_macro_f1']} "
                f"gain={row['gain_over_repeat']} brake_f1={row['brake_f1']} p95_ms={row['p95_ms']}"
            )


if __name__ == "__main__":
    main()
