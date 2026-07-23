#!/usr/bin/env python3
"""Lock a minimap vehicle-anchor hypothesis using geometry only.

This deliberately has no action, event, or future-label input.  It searches a
small plausible central grid for the point that is most consistently nearest
the active cyan route across *development-train* recordings.  The resulting
JSON is a train-only configuration artefact; validation must not be used to
move the anchor afterwards.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX, route_colour_likelihood


def sampled_rows(manifest: Path, max_per_session: int) -> list[dict]:
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in read_jsonl(manifest):
        if row.get("valid", True):
            by_session[row["session_id"]].append(row)
    result: list[dict] = []
    for rows in by_session.values():
        rows.sort(key=lambda row: row["frame_id"])
        take = min(len(rows), max_per_session)
        indices = np.linspace(0, len(rows) - 1, take, dtype=int)
        result.extend(rows[index] for index in np.unique(indices))
    return result


def route_coordinates(row: dict, threshold: float) -> tuple[np.ndarray, tuple[int, int]]:
    with Image.open(row["absolute_file"]) as image:
        minimap = crop_minimap(image, MINIMAP_BOX)
    likelihood = route_colour_likelihood(minimap)
    coordinates = np.argwhere(likelihood >= threshold)[:, ::-1].astype(np.float32)
    return coordinates, likelihood.shape


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-x", type=float, default=0.43)
    parser.add_argument("--max-x", type=float, default=0.57)
    parser.add_argument("--min-y", type=float, default=0.43)
    parser.add_argument("--max-y", type=float, default=0.57)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--max-frames-per-session", type=int, default=150)
    parser.add_argument("--likelihood-threshold", type=float, default=0.35)
    args = parser.parse_args()
    if args.step <= 0 or args.max_frames_per_session < 1:
        raise SystemExit("--step and --max-frames-per-session must be positive")
    rows = sampled_rows(args.train_manifest, args.max_frames_per_session)
    if not rows:
        raise SystemExit("no valid train rows")
    extracted = [route_coordinates(row, args.likelihood_threshold) for row in rows]
    x_values = np.arange(args.min_x, args.max_x + args.step / 2, args.step)
    y_values = np.arange(args.min_y, args.max_y + args.step / 2, args.step)
    candidates = [(float(x), float(y)) for y in y_values for x in x_values]
    scores = []
    for anchor_x, anchor_y in candidates:
        distances: list[float] = []
        for coordinates, (height, width) in extracted:
            if not len(coordinates):
                continue
            anchor = np.array([anchor_x * (width - 1), anchor_y * (height - 1)], dtype=np.float32)
            distances.append(float(np.linalg.norm(coordinates - anchor, axis=1).min()))
        # Median is robust to junctions/occlusion; p90 prevents an anchor that
        # only coincides with the line in a small subset of route states.
        scores.append({
            "anchor_normalized_xy": [anchor_x, anchor_y],
            "route_coverage": len(distances) / len(extracted),
            "median_nearest_route_distance_pixels": float(np.median(distances)) if distances else float("inf"),
            "p90_nearest_route_distance_pixels": float(np.quantile(distances, 0.90)) if distances else float("inf"),
        })
    scores.sort(key=lambda value: (value["median_nearest_route_distance_pixels"], value["p90_nearest_route_distance_pixels"]))
    winner = scores[0]
    payload = {
        "status": "train_only_geometry_calibration",
        "important_constraint": "No action labels, key events, future labels, or validation frames were read.",
        "train_manifest": str(args.train_manifest),
        "sampled_frames": len(rows),
        "sessions": len({row["session_id"] for row in rows}),
        "route_likelihood": "transparent cyan likelihood; thresholded only for nearest-route distance",
        "search_grid": {"x": [args.min_x, args.max_x, args.step], "y": [args.min_y, args.max_y, args.step]},
        "selected_anchor_normalized_xy": winner["anchor_normalized_xy"],
        "selected_score": winner,
        "top_candidates": scores[:12],
        "lock_rule": "Treat selected_anchor_normalized_xy as fixed for all subsequent validation audits.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    main()
