#!/usr/bin/env python3
"""Suggest an action-label offset from throttle/brake transitions and visual motion.

This is a calibration aid, not a ground-truth latency measurement. Confirm the
suggested value in shadow mode before using it for a training manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def motion_energy(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        # Exclude the HUD-heavy lower-left region; the signal remains deliberately
        # coarse because this only identifies approximate timing.
        image = image.convert("L").resize((96, 54), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)
        return array[:42, 20:]


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-7 or b.std() < 1e-7:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--max-offset-ms", type=int, default=500)
    parser.add_argument("--step-ms", type=int, default=25)
    args = parser.parse_args()
    labels = read_jsonl(args.session / "labels.jsonl")
    if len(labels) < 30:
        raise SystemExit("Need at least 30 labeled frames for an offset estimate.")

    valid_labels, images = [], []
    for label in labels:
        path = args.session / label["file"]
        if path.exists() and not label.get("flags", {}).get("duplicate_candidate", False):
            valid_labels.append(label)
            images.append(motion_energy(path))
    if len(images) < 30:
        raise SystemExit("Not enough valid frame files.")

    energy = np.asarray([np.mean(np.abs(curr - prev)) for prev, curr in zip(images, images[1:])])
    times = np.asarray([label["frame_receipt_ts_ns"] for label in valid_labels], dtype=np.int64)
    command = np.asarray([
        label["action"]["throttle"] - label["action"]["brake_reverse"] for label in valid_labels
    ], dtype=np.float32)
    command_change = np.abs(np.diff(command))
    candidates = []
    for offset_ms in range(-args.max_offset_ms, args.max_offset_ms + 1, args.step_ms):
        shifted_times = times[:-1] + offset_ms * 1_000_000
        indices = np.searchsorted(times[1:], shifted_times, side="left")
        indices = np.clip(indices, 0, len(energy) - 1)
        candidates.append((offset_ms, correlation(command_change, energy[indices])))
    candidates.sort(key=lambda item: item[1], reverse=True)
    print(json.dumps({
        "session": str(args.session),
        "suggested_label_offset_ms": candidates[0][0],
        "warning": "Treat this as a starting point; validate in shadow mode.",
        "top_candidates": [{"offset_ms": offset, "correlation": round(score, 4)} for offset, score in candidates[:10]],
    }, indent=2))


if __name__ == "__main__":
    main()
