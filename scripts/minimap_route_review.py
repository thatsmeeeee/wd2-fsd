#!/usr/bin/env python3
"""Native macOS one-click review for minimap-route geometry.

The reviewer sees only the current minimap and an orange anchor marker.  No
action labels, future frames, or gameplay image are shown.  Every answer is
appended immediately so closing the window never loses completed work.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import objc
import numpy as np
from Cocoa import (  # type: ignore[import-untyped]
    NSApp,
    NSApplication,
    NSApplicationActivationPolicyRegular,
    NSBackingStoreBuffered,
    NSBezelStyleRounded,
    NSButton,
    NSFont,
    NSImage,
    NSImageView,
    NSMakeRect,
    NSScreen,
    NSTextAlignmentCenter,
    NSTextField,
    NSWindow,
    NSWindowStyleMaskClosable,
    NSWindowStyleMaskMiniaturizable,
    NSWindowStyleMaskTitled,
    NSObject,
)
from PIL import Image, ImageDraw

from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX, largest_component, route_colour_mask


ANCHOR = (0.45, 0.51)
CHOICES = (
    ("left", "[A]  Levý ohyb", "a"),
    ("straight", "[W]  Rovně", "w"),
    ("right", "[D]  Pravý ohyb", "d"),
    ("turnaround", "[X]  Otočit se", "x"),
    ("arrived", "[F]  Cíl / konec route", "f"),
    ("uncertain", "[S]  Nejasné", "s"),
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def geometry_bucket(row: dict) -> str:
    """Assign a coarse shape bucket from the current map only.

    This is solely for obtaining an informative human-review queue.  It is not
    shown to the reviewer, is not an action label, and is not a route model.
    """
    with Image.open(row["absolute_file"]) as image:
        component = largest_component(route_colour_mask(crop_minimap(image, MINIMAP_BOX)))
    height, width = component.shape
    coordinates = np.argwhere(component)[:, ::-1].astype(np.float64)
    if len(coordinates) < 80:
        return "uncertain"
    anchor = np.array([ANCHOR[0] * (width - 1), ANCHOR[1] * (height - 1)])
    source = coordinates[np.linalg.norm(coordinates - anchor, axis=1).argmin()]
    delta = coordinates - source
    distance = np.linalg.norm(delta, axis=1)
    near = delta[(distance >= 10) & (distance <= 35)]
    far = delta[(distance >= 45) & (distance <= 105)]
    if not len(near) or not len(far):
        return "uncertain"
    near_vector, far_vector = near.mean(axis=0), far.mean(axis=0)
    normalization = np.linalg.norm(near_vector) * np.linalg.norm(far_vector)
    if normalization < 1e-6:
        return "uncertain"
    cross = float((near_vector[0] * far_vector[1] - near_vector[1] * far_vector[0]) / normalization)
    if cross <= -0.18:
        return "counterclockwise"
    if cross >= 0.18:
        return "clockwise"
    return "straight"


def select_geometry_balanced(rows: list[dict], *, count: int, rng: random.Random) -> list[dict]:
    """Sample coarse geometry buckets evenly without consulting any actions."""
    by_session: dict[str, list[dict]] = {}
    for row in rows:
        by_session.setdefault(row["session_id"], []).append(row)
    candidates: list[dict] = []
    for session_rows in by_session.values():
        rng.shuffle(session_rows)
        candidates.extend(session_rows[: min(240, len(session_rows))])
    buckets: dict[str, list[dict]] = {name: [] for name in ("counterclockwise", "clockwise", "straight", "uncertain")}
    for row in candidates:
        buckets[geometry_bucket(row)].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected: list[dict] = []
    names = ("counterclockwise", "clockwise", "straight", "uncertain")
    while len(selected) < count and any(buckets.values()):
        for name in names:
            if buckets[name] and len(selected) < count:
                selected.append(buckets[name].pop())
    return selected


def build_queue(manifest: Path, queue_path: Path, *, count: int, seed: int) -> list[dict]:
    """Select a label-blind geometry-balanced queue and render its review cards."""
    rows = [row for row in read_jsonl(manifest) if row.get("valid", True)]
    rng = random.Random(seed)
    selected = select_geometry_balanced(rows, count=count, rng=rng)
    if not selected:
        raise SystemExit("manifest does not contain valid frames")
    asset_dir = queue_path.parent / f"{queue_path.stem}-cards"
    cases = []
    for index, row in enumerate(selected, start=1):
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
                "case_id": f"{row['session_id']}:{row['frame_id']}",
                "session_id": row["session_id"],
                "route_id": row.get("route_id"),
                "frame_id": row["frame_id"],
                "observation_timestamp_ns": row["observation_timestamp_ns"],
                "card": str(card_path.resolve()),
            }
        )
    write_json(
        queue_path,
        {
            "purpose": "Human geometric review only; no action labels are embedded.",
            "sampling": "coarse current-frame geometry balanced; hidden from reviewer",
            "anchor_normalized_xy": list(ANCHOR),
            "question": "What does the blue route do first from the orange anchor?",
            "choices": [choice[0] for choice in CHOICES],
            "cases": cases,
        },
    )
    return cases


def append_answer(path: Path, case: dict, answer: str) -> None:
    record = {
        "case_id": case["case_id"],
        "session_id": case["session_id"],
        "route_id": case["route_id"],
        "frame_id": case["frame_id"],
        "observation_timestamp_ns": case["observation_timestamp_ns"],
        "human_route_geometry": answer,
        "answered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class ReviewController(NSObject):
    def initWithCases_output_choices_prompt_(
        self, cases: list[dict], output: Path, choices: tuple, prompt: str
    ):
        self = objc.super(ReviewController, self).init()
        if self is None:
            return None
        self.cases = cases
        self.output = output
        self.choices = choices
        self.prompt_text = prompt
        self.index = 0
        return self

    def build_window(self) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        width, height = 680, 875
        origin_x = screen.origin.x + (screen.size.width - width) / 2
        origin_y = screen.origin.y + (screen.size.height - height) / 2
        style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(origin_x, origin_y, width, height), style, NSBackingStoreBuffered, False
        )
        self.window.setTitle_("WD2 minimap route review")
        content = self.window.contentView()
        self.prompt = NSTextField.labelWithString_(self.prompt_text)
        self.prompt.setFrame_(NSMakeRect(18, 830, 644, 26))
        self.prompt.setAlignment_(NSTextAlignmentCenter)
        self.prompt.setFont_(NSFont.boldSystemFontOfSize_(17))
        content.addSubview_(self.prompt)
        self.status = NSTextField.labelWithString_("")
        self.status.setFrame_(NSMakeRect(18, 803, 644, 20))
        self.status.setAlignment_(NSTextAlignmentCenter)
        content.addSubview_(self.status)
        self.image_view = NSImageView.alloc().initWithFrame_(NSMakeRect(34, 88, 612, 714))
        self.image_view.setImageScaling_(2)
        content.addSubview_(self.image_view)
        button_width = 106
        button_gap = 4
        total_width = len(self.choices) * (button_width + button_gap) - button_gap
        first_x = (width - total_width) / 2
        for index, (answer, title, key) in enumerate(self.choices):
            button = NSButton.alloc().initWithFrame_(
                NSMakeRect(first_x + index * (button_width + button_gap), 28, button_width, 42)
            )
            button.setTitle_(title)
            button.setBezelStyle_(NSBezelStyleRounded)
            button.setTarget_(self)
            button.setAction_("answer:")
            button.setRepresentedObject_(answer)
            button.setKeyEquivalent_(key)
            content.addSubview_(button)
        self.show_case()
        self.window.makeKeyAndOrderFront_(None)

    def show_case(self) -> None:
        if self.index >= len(self.cases):
            self.image_view.setImage_(None)
            self.prompt.setStringValue_("Hotovo — všechny odpovědi jsou bezpečně uložené.")
            self.status.setStringValue_(str(self.output))
            print(json.dumps({"status": "complete", "output": str(self.output)}))
            NSApp.terminate_(None)
            return
        case = self.cases[self.index]
        image = NSImage.alloc().initWithContentsOfFile_(case["card"])
        self.image_view.setImage_(image)
        keys = " / ".join(choice[2].upper() for choice in self.choices)
        self.status.setStringValue_(f"Případ {self.index + 1} z {len(self.cases)}  •  {keys}")

    def answer_(self, sender) -> None:
        if self.index >= len(self.cases):
            return
        append_answer(self.output, self.cases[self.index], str(sender.representedObject()))
        self.index += 1
        self.show_case()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be positive")
    queue_path = args.output.with_suffix(".queue.json")
    if queue_path.exists():
        queue = json.loads(queue_path.read_text(encoding="utf-8"))["cases"]
    else:
        queue = build_queue(args.manifest, queue_path, count=args.count, seed=args.seed)
    completed = {row["case_id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    remaining = [case for case in queue if case["case_id"] not in completed]
    print(json.dumps({"queue": str(queue_path), "remaining": len(remaining), "output": str(args.output)}))
    if args.prepare_only:
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = ReviewController.alloc().initWithCases_output_choices_prompt_(
        remaining,
        args.output,
        CHOICES,
        "Co udělá modrá route jako první od oranžového bodu?",
    )
    controller.build_window()
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
