#!/usr/bin/env python3
"""Measure whether simple scene/minimap temporal change is available as a feature.

This is a data audit, not an ego-motion estimator. It reports luminance frame
difference by the current event target; a positive result only justifies a
later explicit feature prototype, never a driving decision.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

from wd2_controller.data import action_target, crop_minimap, read_jsonl


def motion(image_path: str, previous: np.ndarray | None, minimap: bool) -> tuple[np.ndarray, float | None]:
    with Image.open(image_path) as image:
        if minimap:
            image = crop_minimap(image, (0.0, 0.67, 0.16, 1.0))
        values = np.asarray(image.convert("L").resize((64, 36)), dtype=np.float32) / 255.0
    return values, None if previous is None else float(np.abs(values - previous).mean())


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    array = np.asarray(values)
    return {"count": int(len(array)), "mean": float(array.mean()), "p50": float(np.quantile(array, .5)), "p95": float(np.quantile(array, .95))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row.get("valid", True)]
    rows.sort(key=lambda row: (row["session_id"], row["frame_id"]))
    by_target: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: {"scene": [], "minimap": []})
    previous_session = None
    previous_frame = None
    previous_scene = previous_map = None
    for row in rows:
        contiguous = previous_session == row["session_id"] and previous_frame is not None and row["frame_id"] == previous_frame + 1
        scene, scene_delta = motion(row["absolute_file"], previous_scene if contiguous else None, False)
        minimap, map_delta = motion(row["absolute_file"], previous_map if contiguous else None, True)
        target = action_target(row, "event")
        key = "brake" if target["brake_reverse"] else "left" if target["steer"] < 0 else "right" if target["steer"] > 0 else "neutral"
        if scene_delta is not None:
            by_target[key]["scene"].append(scene_delta)
            by_target[key]["minimap"].append(map_delta)
        previous_session, previous_frame, previous_scene, previous_map = row["session_id"], row["frame_id"], scene, minimap
    payload = {
        "status": "audit_only",
        "manifest": str(args.manifest),
        "feature": "64x36 mean absolute luminance difference between consecutive frames",
        "caveat": "Pixel motion is not calibrated ego speed or route intent.",
        "by_current_event_target": {key: {name: summarize(values) for name, values in groups.items()} for key, groups in by_target.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
