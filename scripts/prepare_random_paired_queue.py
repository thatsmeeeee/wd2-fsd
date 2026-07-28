#!/usr/bin/env python3
"""Prepare a random route-balanced paired route/screen review queue."""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from wd2_controller.data import read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX


def mask_screen(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    left, top, right, bottom = MINIMAP_BOX
    draw.rectangle((int(left * width), int(top * height), int(right * width), int(bottom * height)), fill="black")
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exclude-labels", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=907)
    parser.add_argument("--geometry-stratified", action="store_true")
    parser.add_argument("--geometry-bucket", choices=("counterclockwise", "clockwise", "straight", "uncertain"))
    args = parser.parse_args()
    excluded = {row["case_id"] for path in args.exclude_labels for row in read_jsonl(path)}
    rows = [row for row in read_jsonl(args.manifest) if row.get("valid", True)]
    by_session = collections.defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    eligible = []
    geometry_bucket_fn = None
    if args.geometry_bucket:
        from minimap_route_review import geometry_bucket as geometry_bucket_fn
    for session_rows in by_session.values():
        session_rows.sort(key=lambda row: int(row["frame_id"]))
        for end in range(args.steps - 1, len(session_rows)):
            context = session_rows[end - args.steps + 1:end + 1]
            if all(int(next_row["frame_id"]) == int(previous["frame_id"]) + 1 for previous, next_row in zip(context, context[1:])):
                row = context[-1]
                if f"{row['session_id']}:{row['frame_id']}" not in excluded:
                    if geometry_bucket_fn is None or geometry_bucket_fn(row) == args.geometry_bucket:
                        eligible.append((row, context))
    by_route = collections.defaultdict(list)
    if args.geometry_stratified:
        from minimap_route_review import geometry_bucket

        by_stratum = collections.defaultdict(list)
        for row, context in eligible:
            bucket = geometry_bucket(row)
            by_stratum[(row["route_id"], bucket)].append((row, context))
        rng = random.Random(args.seed)
        for candidates in by_stratum.values():
            rng.shuffle(candidates)
        strata = sorted(by_stratum)
        selected = []
        for index in range(args.count):
            stratum = strata[index % len(strata)]
            if by_stratum[stratum]:
                selected.append(by_stratum[stratum].pop())
        if len(selected) < args.count:
            raise SystemExit(f"only {len(selected)} eligible geometry-stratified cases")
    else:
        for row, context in eligible:
            by_route[row["route_id"]].append((row, context))
        rng = random.Random(args.seed)
        routes = sorted(by_route)
        for candidates in by_route.values():
            rng.shuffle(candidates)
        selected = []
        for index in range(args.count):
            route = routes[index % len(routes)]
            if not by_route[route]:
                break
            selected.append(by_route[route].pop())
    rng.shuffle(selected)
    if len(selected) < args.count:
        raise SystemExit(f"only {len(selected)} eligible route-balanced cases")
    queue_path = args.output
    card_dir = queue_path.parent / f"{queue_path.stem}-cards"
    cases = []
    for index, (row, context) in enumerate(selected, start=1):
        tile_width, tile_height, columns = 256, 144, 5
        montage = Image.new("RGB", (columns * tile_width, 3 * tile_height), "black")
        for frame_index, frame in enumerate(context):
            with Image.open(frame["absolute_file"]) as image:
                tile = mask_screen(image).resize((tile_width, tile_height), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(tile)
            color = "red" if frame_index == len(context) - 1 else "white"
            draw.rectangle((1, 1, tile_width - 2, tile_height - 2), outline=color, width=4 if color == "red" else 1)
            draw.text((6, 6), f"-{len(context) - frame_index - 1}", fill=color)
            montage.paste(tile, ((frame_index % columns) * tile_width, (frame_index // columns) * tile_height))
        card_path = card_dir / f"{index:03d}.jpg"
        card_path.parent.mkdir(parents=True, exist_ok=True)
        montage.save(card_path, quality=90, optimize=True)
        cases.append({
            "case_id": f"{row['session_id']}:{row['frame_id']}",
            "session_id": row["session_id"], "route_id": row["route_id"], "frame_id": row["frame_id"],
            "observation_timestamp_ns": row["observation_timestamp_ns"],
            "context_steps": args.steps, "context_frame_ids": [frame["frame_id"] for frame in context],
            "card": str(card_path.resolve()),
        })
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    sampling = "route-balanced geometry-targeted: " + args.geometry_bucket if args.geometry_bucket else "route x current-minimap geometry stratified" if args.geometry_stratified else "route-balanced natural prevalence"
    queue_path.write_text(json.dumps({"purpose": "random route-balanced paired route/screen review", "sampling": sampling, "seed": args.seed, "input_contract": "same case_id; current minimap plus causal masked screen context; no actions or future frames", "cases": cases}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"queue": str(queue_path), "cases": len(cases), "routes": dict(collections.Counter(row["route_id"] for row in cases)), "excluded": len(excluded)}))


if __name__ == "__main__":
    main()
