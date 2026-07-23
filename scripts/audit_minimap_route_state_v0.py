#!/usr/bin/env python3
"""Audit a causal, confidence-aware first-turn state from the current minimap.

The vehicle reference is intentionally a fixed minimap anchor hypothesis.  The
script must be judged from its overlays before its states are used anywhere:
it is a falsifiable geometry audit, not a route parser or controller.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wd2_controller.data import action_target, crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX, largest_component, route_colour_mask


STATE_NAMES = ("counterclockwise", "straight", "clockwise", "no_confident_turn")


def endpoint_nearest_center(coordinates_xy: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, float]:
    """Approximate route endpoints by a two-pass component diameter.

    The cyan line is thick, so this avoids fragile pixel skeletonisation.  For a
    connected route polyline the two farthest extremes are its usable endpoints;
    selecting the one nearest the minimap centre is the V1 vehicle-proxy
    hypothesis.  No player HUD icon is used.
    """
    first = coordinates_xy[np.linalg.norm(coordinates_xy - center, axis=1).argmax()]
    second = coordinates_xy[np.linalg.norm(coordinates_xy - first, axis=1).argmax()]
    endpoints = np.stack([first, second])
    distances = np.linalg.norm(endpoints - center, axis=1)
    selected = int(distances.argmin())
    return endpoints[selected], float(distances[selected])


def route_state(
    image_path: str, *, anchor_x: float, anchor_y: float, source_mode: str
) -> tuple[Image.Image, np.ndarray, dict[str, object]]:
    """Extract first-turn geometry using only pixels at the current frame."""
    with Image.open(image_path) as image:
        minimap = crop_minimap(image, MINIMAP_BOX).convert("RGB")
    component = largest_component(route_colour_mask(minimap))
    height, width = component.shape
    coordinates_yx = np.argwhere(component)
    anchor = np.array([anchor_x * (width - 1), anchor_y * (height - 1)])
    if len(coordinates_yx) < 80:
        return minimap, component, {"state": "no_confident_turn", "confidence": 0.0}
    coordinates_xy = coordinates_yx[:, ::-1].astype(np.float64)
    if source_mode == "fixed_anchor":
        distances_to_anchor = np.linalg.norm(coordinates_xy - anchor, axis=1)
        source = coordinates_xy[int(distances_to_anchor.argmin())]
        source_distance = float(distances_to_anchor.min())
    elif source_mode == "endpoint_nearest_center":
        source, source_distance = endpoint_nearest_center(coordinates_xy, anchor)
    else:
        raise ValueError(f"unknown source mode: {source_mode}")
    deltas = coordinates_xy - source
    distances = np.linalg.norm(deltas, axis=1)
    near = deltas[(distances >= 10) & (distances <= 35)]
    far = deltas[(distances >= 45) & (distances <= 105)]
    near_vector = near.mean(axis=0) if len(near) else np.zeros(2)
    far_vector = far.mean(axis=0) if len(far) else np.zeros(2)
    near_length, far_length = np.linalg.norm(near_vector), np.linalg.norm(far_vector)
    cross = (
        0.0
        if not near_length * far_length
        else float((near_vector[0] * far_vector[1] - near_vector[1] * far_vector[0]) / (near_length * far_length))
    )
    confidence = float(
        min(1.0, len(coordinates_xy) / 450)
        * min(1.0, near_length / 18)
        * min(1.0, far_length / 28)
        * max(0.0, 1 - source_distance / (55 if source_mode == "fixed_anchor" else 135))
    )
    state = "no_confident_turn"
    if confidence >= 0.22:
        state = "counterclockwise" if cross <= -0.18 else "clockwise" if cross >= 0.18 else "straight"
    return minimap, component, {
        "state": state,
        "source_mode": source_mode,
        "confidence": confidence,
        "anchor_xy": anchor.tolist(),
        "source_xy": source.tolist(),
        "source_distance_pixels": source_distance,
        "near_vector_xy": near_vector.tolist(),
        "far_vector_xy": far_vector.tolist(),
        "turn_cross": cross,
        "route_pixels": int(len(coordinates_xy)),
    }


def future_label(rows: list[dict], index: int, horizon_ticks: int) -> str | None:
    if action_target(rows[index], "event")["steer"]:
        return None
    frame_id = rows[index]["frame_id"]
    for offset in range(1, horizon_ticks + 1):
        candidate = index + offset
        if candidate >= len(rows) or rows[candidate]["frame_id"] != frame_id + offset:
            return None
        steer = action_target(rows[candidate], "event")["steer"]
        if steer:
            return "left" if steer < 0 else "right"
    return "none"


def overlay(minimap: Image.Image, component: np.ndarray, state: dict[str, object]) -> Image.Image:
    values = np.asarray(minimap, dtype=np.uint8).copy()
    values[component] = np.array([255, 48, 255], dtype=np.uint8)
    image = Image.fromarray(values).resize((408, 476), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for key, colour in (("anchor_xy", "orange"), ("source_xy", "yellow")):
        if key not in state:
            continue
        x, y = (float(value) * 2 for value in state[key])
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=colour, width=3)
    return image


def contact_sheet(samples: list[tuple[dict, Image.Image, np.ndarray, dict[str, object], str]], output: Path) -> None:
    if not samples:
        return
    cell_width, cell_height, caption_height, columns = 408, 476, 44, 4
    rows = (len(samples) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * (cell_height + caption_height)), "black")
    draw = ImageDraw.Draw(sheet)
    for index, (row, minimap, component, state, label) in enumerate(samples):
        x, y = index % columns * cell_width, index // columns * (cell_height + caption_height)
        sheet.paste(overlay(minimap, component, state), (x, y))
        caption = f"{row['session_id'][-8:]} f{row['frame_id']} {state['state']} c={state['confidence']:.2f}"
        draw.text((x + 4, y + cell_height + 4), caption, fill="white")
        draw.text((x + 4, y + cell_height + 22), f"future label (audit only): {label}", fill="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--horizon-ticks", type=int, default=9)
    parser.add_argument("--anchor-x", type=float, default=0.50)
    parser.add_argument("--anchor-y", type=float, default=0.75)
    parser.add_argument("--source-mode", choices=("fixed_anchor", "endpoint_nearest_center"), default="fixed_anchor")
    parser.add_argument("--samples-per-state", type=int, default=3)
    parser.add_argument("--only-sample-state", choices=STATE_NAMES)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row.get("valid", True)]
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    confidence: dict[str, list[float]] = collections.defaultdict(list)
    samples: dict[str, dict[str, tuple[dict, Image.Image, np.ndarray, dict[str, object], str]]] = collections.defaultdict(dict)
    total, eligible = 0, 0
    for session_id, session_rows in sorted(by_session.items()):
        session_rows.sort(key=lambda row: row["frame_id"])
        for index, row in enumerate(session_rows):
            minimap, component, state = route_state(
                row["absolute_file"],
                anchor_x=args.anchor_x,
                anchor_y=args.anchor_y,
                source_mode=args.source_mode,
            )
            total += 1
            label = future_label(session_rows, index, args.horizon_ticks)
            if label is None:
                continue
            eligible += 1
            name = str(state["state"])
            counts[name][label] += 1
            confidence[name].append(float(state["confidence"]))
            samples[name].setdefault(session_id, (row, minimap, component, state, label))
    states_to_sample = (args.only_sample_state,) if args.only_sample_state else STATE_NAMES
    ordered_samples = [
        sample for state in states_to_sample for _, sample in sorted(samples[state].items())[: args.samples_per_state]
    ]
    contact_sheet(ordered_samples, args.contact_sheet)
    payload = {
        "status": "audit_only",
        "feature_source": "current minimap route mask only",
        "anchor_hypothesis_normalized_xy": [args.anchor_x, args.anchor_y],
        "source_mode": args.source_mode,
        "future_label": "first future event-target steering onset; evaluation only",
        "horizon_ticks": args.horizon_ticks,
        "frames": total,
        "eligible_future_labels": eligible,
        "by_route_state": {
            state: {
                "count": int(sum(counts[state].values())),
                "future_label_distribution": dict(counts[state]),
                "mean_confidence": float(np.mean(confidence[state])) if confidence[state] else 0.0,
            }
            for state in STATE_NAMES
        },
        "contact_sheet": str(args.contact_sheet),
        "promotion_rule": (
            "The anchor and turn geometry must visually align with the active route across sessions, and state "
            "groups must show a stable future-label separation before any route_state feature is prepared for V6."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
