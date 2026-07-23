#!/usr/bin/env python3
"""Review diverse historical screens, enriched near steering actions but labelled visually."""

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


ACTION_OFFSETS_NS = (-2_000_000_000, -1_000_000_000, -500_000_000, 0, 500_000_000, 1_000_000_000)


def historical_sample(rows: list[dict], *, count: int, seed: int) -> list[dict]:
    frames_by_session: dict[str, list[dict]] = {}
    for row in rows:
        frames_by_session.setdefault(row["session_id"], []).append(row)
    for frames in frames_by_session.values():
        frames.sort(key=lambda row: int(row["observation_timestamp_ns"]))
    sessions = sorted(frames_by_session)
    per_session, remainder = divmod(count, len(sessions))
    rng, selected = random.Random(seed), []
    for index, session_id in enumerate(sessions):
        session_count = per_session + (1 if index < remainder else 0)
        frames = frames_by_session[session_id]
        candidates = {}
        for seed_row in frames:
            pulse = seed_row.get("action_pulse_next_window", {})
            if not (pulse.get("A") or pulse.get("D")):
                continue
            for offset_ns in ACTION_OFFSETS_NS:
                row = nearest_frame(frames, int(seed_row["observation_timestamp_ns"]) + offset_ns)
                candidates[f"{row['session_id']}:{row['frame_id']}"] = row
        targeted_count = round(session_count * 0.70)
        selected.extend(spaced_take(list(candidates.values()), targeted_count, rng, selected))
        selected.extend(spaced_take(frames, session_count - targeted_count, rng, selected))
    rng.shuffle(selected)
    return selected


def build_queue(manifest: Path, queue_path: Path, *, count: int, seed: int) -> list[dict]:
    rows = [row for row in read_jsonl(manifest) if row.get("valid", True)]
    for row in rows:
        row["observation_timestamp_ns"] = row.get("observation_timestamp_ns") or row["frame_receipt_ts_ns"]
    selected = historical_sample(rows, count=count, seed=seed)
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
                "route_id": f"historical:{row['session_id']}",
                "frame_id": row["frame_id"],
                "observation_timestamp_ns": row["observation_timestamp_ns"],
                "card": str(card_path.resolve()),
            }
        )
    write_json(
        queue_path,
        {
            "purpose": "Screen-only branch affordance in historical sessions, independent of recorded A/D actions.",
            "question": "Which driving branches are visibly available now? Ignore navigation intent and recorded keys.",
            "label_definitions": LABEL_DEFINITIONS,
            "sampling": "70% near historical A/D pulse neighborhoods, 30% random; balanced over 14 historical sessions.",
            "seed": seed,
            "cases": cases,
        },
    )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=719)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    queue_path = args.output.with_suffix(".queue.json")
    cases = json.loads(queue_path.read_text(encoding="utf-8"))["cases"] if queue_path.exists() else build_queue(
        args.manifest, queue_path, count=args.count, seed=args.seed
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
    controller.window.setTitle_("WD2 historical screen branch review")
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
