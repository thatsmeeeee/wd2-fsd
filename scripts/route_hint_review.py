#!/usr/bin/env python3
"""Native macOS review for sparse, high-level minimap route hints."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from Cocoa import NSApp, NSApplication, NSApplicationActivationPolicyRegular
from PIL import Image, ImageDraw

from audit_minimap_ridge_human_geometry import (
    CORE_LABELS,
    feature_vector,
    fit_linear_probe,
    predict_probabilities,
)
from minimap_route_review import ANCHOR, ReviewController, write_json
from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX


CHOICES = (
    ("seek_left", "[A] Další vlevo", "a"),
    ("keep_road", "[W] Drž se cesty", "w"),
    ("seek_right", "[D] Další vpravo", "d"),
    ("turnaround", "[X] Otočit", "x"),
    ("arrived", "[F] Cíl", "f"),
    ("uncertain", "[S] Nejasné", "s"),
)
LABEL_DEFINITIONS = {
    "seek_left": "Příští navigační manévr je odbočení na jinou větev vlevo; nejde o malý ohyb silnice.",
    "keep_road": "Zůstaň na současné silnici a sleduj její průběh, i když se lokálně stáčí.",
    "seek_right": "Příští navigační manévr je odbočení na jinou větev vpravo; nejde o malý ohyb silnice.",
    "turnaround": "Route vyžaduje návrat nebo otočení do protisměru.",
    "arrived": "Aktivní route končí v cíli nebo už není kam pokračovat.",
    "uncertain": "Z minimapy nelze high-level hint spolehlivě určit.",
}
SAMPLING_QUOTAS_PER_ROUTE = {"left": 40, "right": 40, "straight": 75, "arrived": 10}


def full_train_sampling_predictions(human_features: Path, train_features: Path) -> list[dict]:
    human = [
        row for row in read_jsonl(human_features) if row["human_route_geometry"] in CORE_LABELS
    ]
    train = read_jsonl(train_features)
    label_index = {name: index for index, name in enumerate(CORE_LABELS)}
    human_x = np.stack([feature_vector(row, "top1_geometry") for row in human])
    human_y = np.asarray([label_index[row["human_route_geometry"]] for row in human])
    parameters = fit_linear_probe(human_x, human_y)
    train_x = np.stack([feature_vector(row, "top1_geometry") for row in train])
    probabilities = predict_probabilities(train_x, parameters)
    for row, probability in zip(train, probabilities):
        row["sampling_bucket"] = CORE_LABELS[int(probability.argmax())]
        row["sampling_confidence"] = float(probability.max())
    return train


def spaced_take(
    candidates: list[dict], count: int, rng: random.Random, selected: list[dict]
) -> list[dict]:
    rng.shuffle(candidates)
    result = []
    for minimum_gap_ns in (1_000_000_000, 500_000_000, 0):
        for candidate in candidates:
            if candidate in result or candidate in selected:
                continue
            if all(
                candidate["session_id"] != other["session_id"]
                or abs(
                    int(candidate["observation_timestamp_ns"])
                    - int(other["observation_timestamp_ns"])
                )
                >= minimum_gap_ns
                for other in selected + result
            ):
                result.append(candidate)
            if len(result) == count:
                return result
    raise ValueError(f"could select only {len(result)} of {count} requested cases")


def balanced_sample(
    rows: list[dict], excluded_case_ids: set[str], *, count: int, seed: int
) -> list[dict]:
    rng = random.Random(seed)
    candidates = [
        row
        for row in rows
        if f"{row['session_id']}:{row['frame_id']}" not in excluded_case_ids
    ]
    selected: list[dict] = []
    routes = sorted({row["route_id"] for row in candidates})
    for route in routes:
        for bucket, quota in SAMPLING_QUOTAS_PER_ROUTE.items():
            pool = [
                row
                for row in candidates
                if row["route_id"] == route and row["sampling_bucket"] == bucket
            ]
            selected.extend(spaced_take(pool, quota, rng, selected))
    remaining_count = count - len(selected)
    if remaining_count < 0:
        raise ValueError("count is smaller than fixed sampling quotas")
    if remaining_count:
        uncertain_pool = sorted(
            (row for row in candidates if row not in selected),
            key=lambda row: row["sampling_confidence"],
        )[: max(remaining_count * 20, remaining_count)]
        selected.extend(spaced_take(uncertain_pool, remaining_count, rng, selected))
    rng.shuffle(selected)
    return selected


def build_queue(
    manifest: Path,
    human_features: Path,
    train_features: Path,
    previous_labels: Path,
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
        row["case_id"] for row in read_jsonl(previous_labels)
    } if previous_labels.exists() else set()
    feature_rows = full_train_sampling_predictions(human_features, train_features)
    selected = balanced_sample(feature_rows, excluded, count=count, seed=seed)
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
                "hidden_sampling_bucket": feature_row["sampling_bucket"],
                "hidden_sampling_confidence": feature_row["sampling_confidence"],
            }
        )
    write_json(
        queue_path,
        {
            "purpose": "Human supervision for a sparse high-level route hint; not direct steering.",
            "question": "What high-level navigation hint should vision receive from this minimap?",
            "important_distinction": (
                "Small curvature of the current road is keep_road. seek_left/seek_right means choosing "
                "another road branch."
            ),
            "label_definitions": LABEL_DEFINITIONS,
            "sampling": (
                "500 new development-train frames; route-balanced and enriched for possible maneuvers "
                "using the old geometry model only as a hidden sampler."
            ),
            "sampling_quotas_per_route": SAMPLING_QUOTAS_PER_ROUTE,
            "excluded_previous_geometry_cases": len(excluded),
            "seed": seed,
            "cases": cases,
        },
    )
    return cases


def append_hint_answer(path: Path, case: dict, answer: str) -> None:
    record = {
        "case_id": case["case_id"],
        "session_id": case["session_id"],
        "route_id": case["route_id"],
        "frame_id": case["frame_id"],
        "observation_timestamp_ns": case["observation_timestamp_ns"],
        "human_route_hint": answer,
        "label_contract": "vision_first_route_hint_v1",
        "answered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class HintReviewController(ReviewController):
    def answer_(self, sender) -> None:
        if self.index >= len(self.cases):
            return
        append_hint_answer(self.output, self.cases[self.index], str(sender.representedObject()))
        self.index += 1
        self.show_case()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--human-features", type=Path, required=True)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--previous-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=307)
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
            args.previous_labels,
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
    controller.window.setTitle_("WD2 vision-first route hint review")
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
