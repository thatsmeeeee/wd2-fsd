#!/usr/bin/env python3
"""Prepare a route-balanced review batch enriched for possible right branches."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from Cocoa import NSApp, NSApplication, NSApplicationActivationPolicyRegular
from PIL import Image, ImageDraw

from minimap_route_review import ANCHOR, write_json
from route_hint_review import (
    CHOICES,
    LABEL_DEFINITIONS,
    HintReviewController,
    full_train_sampling_predictions,
    spaced_take,
)
from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX


def targeted_right_sample(
    rows: list[dict], excluded_case_ids: set[str], *, count: int, seed: int
) -> list[dict]:
    rng = random.Random(seed)
    routes = sorted({row["route_id"] for row in rows})
    if count % len(routes):
        raise ValueError("count must divide evenly across route groups")
    per_route = count // len(routes)
    selected: list[dict] = []
    for route in routes:
        candidates = [
            row
            for row in rows
            if row["route_id"] == route
            and row["sampling_bucket"] == "right"
            and f"{row['session_id']}:{row['frame_id']}" not in excluded_case_ids
        ]
        selected.extend(spaced_take(candidates, per_route, rng, selected))
    rng.shuffle(selected)
    return selected


def build_queue(
    manifest: Path,
    human_features: Path,
    train_features: Path,
    exclude_labels: list[Path],
    queue_path: Path,
    *,
    count: int,
    seed: int,
) -> list[dict]:
    manifest_rows = {
        f"{row['session_id']}:{row['frame_id']}": row
        for row in read_jsonl(manifest)
        if row.get("valid", True)
    }
    excluded = {
        row["case_id"] for labels_path in exclude_labels for row in read_jsonl(labels_path)
    }
    selected = targeted_right_sample(
        full_train_sampling_predictions(human_features, train_features),
        excluded,
        count=count,
        seed=seed,
    )
    asset_dir = queue_path.parent / f"{queue_path.stem}-cards"
    cases = []
    for index, feature_row in enumerate(selected, start=1):
        case_id = f"{feature_row['session_id']}:{feature_row['frame_id']}"
        row = manifest_rows[case_id]
        card_path = asset_dir / f"{index:03d}.png"
        with Image.open(row["absolute_file"]) as image:
            minimap = crop_minimap(image, MINIMAP_BOX).convert("RGB")
        draw = ImageDraw.Draw(minimap)
        x, y = ANCHOR[0] * (minimap.width - 1), ANCHOR[1] * (minimap.height - 1)
        radius = max(3, minimap.width // 45)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline="orange", width=3)
        card_path.parent.mkdir(parents=True, exist_ok=True)
        minimap.resize((612, 714), Image.Resampling.NEAREST).save(card_path)
        cases.append(
            {
                "case_id": case_id,
                "session_id": row["session_id"],
                "route_id": row["route_id"],
                "frame_id": row["frame_id"],
                "observation_timestamp_ns": row["observation_timestamp_ns"],
                "card": str(card_path.resolve()),
                "hidden_sampling_bucket": "right",
                "hidden_sampling_confidence": feature_row["sampling_confidence"],
            }
        )
    write_json(
        queue_path,
        {
            "purpose": "Targeted supervision for real high-level seek_right hints versus other route hints.",
            "question": "What high-level navigation hint should vision receive from this minimap?",
            "important_distinction": (
                "Ordinary curvature of the current road is keep_road. seek_right means selecting "
                "another road branch."
            ),
            "label_definitions": LABEL_DEFINITIONS,
            "sampling": (
                "Development-train only; 100 cases per route, enriched from hidden top-1 ridge right "
                "candidates. All human labels remain possible."
            ),
            "excluded_case_count": len(excluded),
            "seed": seed,
            "cases": cases,
        },
    )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--human-features", type=Path, required=True)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--exclude-labels", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    queue_path = args.output.with_suffix(".queue.json")
    if queue_path.exists():
        cases = json.loads(queue_path.read_text(encoding="utf-8"))["cases"]
    else:
        cases = build_queue(
            args.manifest,
            args.human_features,
            args.train_features,
            args.exclude_labels,
            queue_path,
            count=args.count,
            seed=args.seed,
        )
    completed = {row["case_id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    remaining = [case for case in cases if case["case_id"] not in completed]
    print(json.dumps({"queue": str(queue_path), "cases": len(cases), "remaining": len(remaining)}))
    if args.prepare_only:
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = HintReviewController.alloc().initWithCases_output_choices_prompt_(
        remaining,
        args.output,
        CHOICES,
        "Jaký high-level navigační hint má vision dostat?",
    )
    controller.build_window()
    controller.window.setTitle_("WD2 targeted right route hint review")
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
