#!/usr/bin/env python3
"""Audit whether the *current* minimap visibly exposes a route cue.

This is deliberately not a route-intent extractor and it never feeds a model.
It applies a fixed cyan/blue candidate mask to the minimap pixels available at
the current control tick, writes descriptive statistics, and creates a small
contact sheet for manual validation.  Future actions are used only to group
the audit after extraction; they are never part of the feature.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from wd2_controller.data import action_target, crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX, connected_components, route_colour_mask


def component_sizes(mask: np.ndarray) -> list[int]:
    """Return 8-connected component sizes without adding an OpenCV dependency."""
    return [len(component) for component in connected_components(mask)]


def route_colour_features(image_path: str) -> tuple[Image.Image, np.ndarray, dict[str, float | int]]:
    with Image.open(image_path) as image:
        minimap = crop_minimap(image, MINIMAP_BOX).convert("RGB")
    mask = route_colour_mask(minimap)
    sizes = component_sizes(mask)
    pixels = int(mask.sum())
    largest = max(sizes, default=0)
    return minimap, mask, {
        "route_colour_pixels": pixels,
        "route_colour_fraction": float(mask.mean()),
        "components": len(sizes),
        "largest_component_pixels": largest,
        "largest_component_fraction": 0.0 if not pixels else largest / pixels,
    }


def event_name(row: dict[str, object]) -> str:
    target = action_target(row, "event")
    if target["brake_reverse"]:
        return "brake"
    if target["steer"] < 0:
        return "left"
    if target["steer"] > 0:
        return "right"
    return "neutral"


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "p05": float(np.quantile(array, 0.05)),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
    }


def overlay(minimap: Image.Image, mask: np.ndarray) -> Image.Image:
    values = np.asarray(minimap, dtype=np.uint8).copy()
    values[mask] = np.array([255, 48, 255], dtype=np.uint8)
    return Image.fromarray(values).resize((408, 476), Image.Resampling.NEAREST)


def contact_sheet(samples: list[tuple[dict[str, object], Image.Image, np.ndarray]], output: Path) -> None:
    if not samples:
        return
    cell_width, cell_height, caption_height = 408, 476, 30
    columns = 4
    rows = (len(samples) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * (cell_height + caption_height)), "black")
    draw = ImageDraw.Draw(sheet)
    for index, (row, minimap, mask) in enumerate(samples):
        x = (index % columns) * cell_width
        y = (index // columns) * (cell_height + caption_height)
        sheet.paste(overlay(minimap, mask), (x, y))
        caption = f"{row['session_id'][-8:]} frame {row['frame_id']} {event_name(row)}"
        draw.text((x + 4, y + cell_height + 6), caption, fill="white")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--sample-per-event", type=int, default=3)
    parser.add_argument("--minimum-route-colour-pixels", type=int, default=80)
    args = parser.parse_args()
    if args.sample_per_event < 1:
        raise SystemExit("--sample-per-event must be positive")
    rows = [row for row in read_jsonl(args.manifest) if row.get("valid", True)]
    rows.sort(key=lambda row: (row["session_id"], row["frame_id"]))
    metrics: dict[str, list[float]] = collections.defaultdict(list)
    by_event: dict[str, dict[str, list[float]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    by_session: dict[str, list[float]] = collections.defaultdict(list)
    sample_candidates: dict[str, dict[str, tuple[dict[str, object], Image.Image, np.ndarray]]] = collections.defaultdict(dict)
    route_colour_present = 0
    for row in rows:
        minimap, mask, features = route_colour_features(row["absolute_file"])
        event = event_name(row)
        pixels = int(features["route_colour_pixels"])
        route_colour_present += pixels >= args.minimum_route_colour_pixels
        for name, value in features.items():
            metrics[name].append(float(value))
            by_event[event][name].append(float(value))
        by_session[row["session_id"]].append(float(pixels))
        # Keep the first representative per session.  Selecting after the scan
        # makes the visual review cover route/session diversity rather than only
        # the first recording in manifest order.
        sample_candidates[event].setdefault(row["session_id"], (row, minimap, mask))
    ordered_samples = [
        sample
        for event in ("left", "right", "brake", "neutral")
        for _, sample in sorted(sample_candidates[event].items())[: args.sample_per_event]
    ]
    contact_sheet(ordered_samples, args.contact_sheet)
    payload = {
        "status": "audit_only",
        "manifest": str(args.manifest),
        "feature_source": "current minimap pixels at the same frame only",
        "route_colour_candidate": {
            "description": "fixed conservative cyan/blue pixel mask for WD2 navigation cue",
            "minimum_route_colour_pixels": args.minimum_route_colour_pixels,
            "coverage": route_colour_present / len(rows) if rows else 0.0,
            "caveat": "coverage is not route-parser accuracy; HUD icons and compression artefacts may match",
        },
        "contact_sheet": str(args.contact_sheet),
        "overall": {name: summarize(values) for name, values in metrics.items()},
        "by_current_event_target": {
            event: {name: summarize(values) for name, values in groups.items()}
            for event, groups in sorted(by_event.items())
        },
        "by_session_route_colour_pixels": {
            session: summarize(values) for session, values in sorted(by_session.items())
        },
        "promotion_rule": (
            "Do not train a route-conditioned policy from this audit alone. First manually review the "
            "contact sheet and verify that the selected cue is the active route, visible across sessions."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
