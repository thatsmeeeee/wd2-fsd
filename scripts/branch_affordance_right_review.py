#!/usr/bin/env python3
"""Review screen-only branch affordances near previously labelled seek-right hints."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from Cocoa import NSApp, NSApplication, NSApplicationActivationPolicyRegular
from PIL import Image

from branch_affordance_review import (
    LABEL_DEFINITIONS,
    BranchReviewController,
    mask_minimap,
    nearest_frame,
    spaced_take,
    write_json,
)
from wd2_controller.data import read_jsonl


OFFSETS_NS = tuple(range(-3_000_000_000, 3_000_000_001, 250_000_000))


def targeted_sample(
    manifest_rows: list[dict], hints: list[dict], excluded_case_ids: set[str], *, count: int, seed: int
) -> list[dict]:
    frames_by_session: dict[str, list[dict]] = {}
    for row in manifest_rows:
        frames_by_session.setdefault(row["session_id"], []).append(row)
    for frames in frames_by_session.values():
        frames.sort(key=lambda row: int(row["observation_timestamp_ns"]))
    candidates_by_route: dict[str, dict[str, dict]] = {}
    for hint in hints:
        if hint["human_route_hint"] != "seek_right":
            continue
        frames = frames_by_session[hint["session_id"]]
        for offset_ns in OFFSETS_NS:
            row = nearest_frame(frames, int(hint["observation_timestamp_ns"]) + offset_ns)
            case_id = f"{row['session_id']}:{row['frame_id']}"
            if case_id not in excluded_case_ids:
                candidates_by_route.setdefault(row["route_id"], {})[case_id] = row
    routes = sorted(candidates_by_route)
    if not routes or count % len(routes):
        raise ValueError("count must divide evenly among routes containing seek_right candidates")
    rng = random.Random(seed)
    selected: list[dict] = []
    for route in routes:
        selected.extend(spaced_take(list(candidates_by_route[route].values()), count // len(routes), rng, selected))
    rng.shuffle(selected)
    return selected


def build_queue(
    manifest: Path, hint_labels: list[Path], exclude_labels: list[Path], queue_path: Path, *, count: int, seed: int
) -> list[dict]:
    manifest_rows = [row for row in read_jsonl(manifest) if row.get("valid", True)]
    hints = [row for path in hint_labels for row in read_jsonl(path)]
    excluded_case_ids = {row["case_id"] for path in exclude_labels for row in read_jsonl(path)}
    selected = targeted_sample(manifest_rows, hints, excluded_case_ids, count=count, seed=seed)
    asset_dir = queue_path.parent / f"{queue_path.stem}-cards"
    cases = []
    for index, row in enumerate(selected, start=1):
        case_id = f"{row['session_id']}:{row['frame_id']}"
        card_path = asset_dir / f"{index:03d}.jpg"
        with Image.open(row["absolute_file"]) as image:
            masked = mask_minimap(image)
        card_path.parent.mkdir(parents=True, exist_ok=True)
        masked.resize((1024, 576), Image.Resampling.BILINEAR).save(card_path, quality=92)
        cases.append(
            {
                "case_id": case_id,
                "session_id": row["session_id"],
                "route_id": row["route_id"],
                "frame_id": row["frame_id"],
                "observation_timestamp_ns": row["observation_timestamp_ns"],
                "card": str(card_path.resolve()),
            }
        )
    write_json(
        queue_path,
        {
            "purpose": "Screen-only visual branch affordance, enriched near seek_right route hints.",
            "question": "Which driving branches are visibly available now? Ignore navigation intent.",
            "label_definitions": LABEL_DEFINITIONS,
            "sampling": "250 ms neighborhoods from -3 s to +3 s around human seek_right hints; prior batch excluded.",
            "excluded_case_count": len(excluded_case_ids),
            "seed": seed,
            "cases": cases,
        },
    )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hint-labels", type=Path, action="append", required=True)
    parser.add_argument("--exclude-labels", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=250)
    parser.add_argument("--seed", type=int, default=613)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    queue_path = args.output.with_suffix(".queue.json")
    cases = json.loads(queue_path.read_text(encoding="utf-8"))["cases"] if queue_path.exists() else build_queue(
        args.manifest, args.hint_labels, args.exclude_labels, queue_path, count=args.count, seed=args.seed
    )
    completed = {row["case_id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    remaining = [case for case in cases if case["case_id"] not in completed]
    print(json.dumps({"queue": str(queue_path), "cases": len(cases), "remaining": len(remaining)}))
    if args.prepare_only:
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = BranchReviewController.alloc().initWithCases_output_(remaining, args.output)
    controller.build_window()
    controller.window.setTitle_("WD2 targeted right branch review")
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
