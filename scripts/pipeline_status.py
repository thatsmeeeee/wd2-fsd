#!/usr/bin/env python3
"""Compact status for a train → replay → score experiment pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def readable(seconds: float | None) -> str:
    if seconds is None:
        return "odhaduji"
    seconds = max(0, round(seconds))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def elapsed_seconds(pid: int) -> float | None:
    value = subprocess.run(["ps", "-p", str(pid), "-o", "etime="], text=True, capture_output=True).stdout.strip()
    if not value:
        return None
    pieces = [int(piece) for piece in value.split(":")]
    if len(pieces) == 2:
        return pieces[0] * 60 + pieces[1]
    if len(pieces) == 3:
        return pieces[0] * 3600 + pieces[1] * 60 + pieces[2]
    return None


def process_pid(fragment: str) -> int | None:
    lines = subprocess.run(["pgrep", "-f", fragment], text=True, capture_output=True).stdout.splitlines()
    return int(lines[0]) if lines else None


def expected_replay_ticks(manifest: Path, clip_length: int = 10) -> int:
    sessions: dict[str, int] = defaultdict(int)
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line:
            sessions[json.loads(line)["session_id"]] += 1
    return sum(max(0, count - clip_length + 1) for count in sessions.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/v4-development/val-7p5hz.jsonl"))
    args = parser.parse_args()
    metrics = args.run / "vision-only-zero.raw.metrics.json"
    replay = args.run / "vision-only-zero.jsonl"
    scorer_pid = process_pid("score_deployment_parity.py")
    replay_pid = process_pid("evaluate_deployment_parity.py")

    if metrics.exists() and not scorer_pid and not replay_pid:
        print("stav=complete | fáze=hotovo | zbývá=00:00:00")
        return
    if scorer_pid:
        print(f"stav=scoring | fáze=skórování | zbývá=krátce | uplynulo={readable(elapsed_seconds(scorer_pid))}")
        return
    if replay_pid:
        done = sum(1 for _ in replay.open("r", encoding="utf-8")) if replay.exists() else 0
        expected = expected_replay_ticks(args.manifest)
        elapsed = elapsed_seconds(replay_pid)
        remaining = (elapsed / done * max(expected - done, 0)) if elapsed and done else None
        print(
            f"stav=replay | fáze=raw_validace | hotovo={100 * done / max(expected, 1):.1f}% | "
            f"ticky={done}/{expected} | zbývá={readable(remaining)}"
        )
        return
    progress = args.run / "progress.json"
    if progress.exists():
        data = json.loads(progress.read_text(encoding="utf-8"))
        print(
            f"stav={data.get('status')} | fáze=trénink | "
            f"epocha={data.get('epoch')}/{data.get('total_epochs')} | "
            f"hotovo={data.get('percent', 0):.1f}% | "
            f"zbývá={readable(data.get('eta_seconds'))}"
        )
        return
    print("stav=čeká | fáze=neznámá | zbývá=odhaduji")


if __name__ == "__main__":
    main()
