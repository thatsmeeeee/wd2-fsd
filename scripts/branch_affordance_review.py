#!/usr/bin/env python3
"""Native macOS screen-only review of currently visible driving branches."""

from __future__ import annotations

import argparse
import collections
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import objc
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

from wd2_controller.data import read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX


CHOICES = (
    ("follow_current", "[W] Drž současnou silnici", "w"),
    ("left_branch", "[A] Levá větev", "a"),
    ("right_branch", "[D] Pravá větev", "d"),
    ("multiple_complex", "[X] Více / komplexní", "x"),
    ("blocked_recovery", "[V] Zablokováno / recovery", "v"),
    ("uncertain", "[S] Nejasné", "s"),
)
LABEL_DEFINITIONS = {
    "follow_current": "Je vidět jen pokračování aktuální průjezdné silnice; její běžný oblouk sem patří.",
    "left_branch": "Je teď vidět samostatná bezpečně průjezdná větev vlevo.",
    "right_branch": "Je teď vidět samostatná bezpečně průjezdná větev vpravo.",
    "multiple_complex": "Je vidět více relevantních větví nebo složitá křižovatka a jedna strana nestačí.",
    "blocked_recovery": "Auto není v normálním lane-follow stavu: kolize, překážka, mimo silnici nebo recovery.",
    "uncertain": "Z obrazu nelze spolehlivě určit průjezdnou možnost.",
}
SEED_HINTS = {"seek_left", "seek_right", "turnaround"}
SEED_OFFSETS_NS = (-1_500_000_000, -500_000_000, 0, 750_000_000, 1_500_000_000)


def mask_minimap(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    left, top, right, bottom = MINIMAP_BOX
    draw.rectangle(
        (int(left * width), int(top * height), int(right * width), int(bottom * height)),
        fill="black",
    )
    return image


def nearest_frame(frames: list[dict], timestamp_ns: int) -> dict:
    return min(frames, key=lambda row: abs(int(row["observation_timestamp_ns"]) - timestamp_ns))


def seed_neighborhoods(manifest_rows: list[dict], hint_labels: list[dict]) -> list[dict]:
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in manifest_rows:
        by_session[row["session_id"]].append(row)
    for frames in by_session.values():
        frames.sort(key=lambda row: int(row["observation_timestamp_ns"]))
    candidates = []
    for label in hint_labels:
        if label["human_route_hint"] not in SEED_HINTS:
            continue
        frames = by_session[label["session_id"]]
        start, end = (
            int(frames[0]["observation_timestamp_ns"]),
            int(frames[-1]["observation_timestamp_ns"]),
        )
        for offset in SEED_OFFSETS_NS:
            timestamp = int(label["observation_timestamp_ns"]) + offset
            if start <= timestamp <= end:
                candidates.append(nearest_frame(frames, timestamp))
    return candidates


def spaced_take(candidates: list[dict], count: int, rng: random.Random, selected: list[dict]) -> list[dict]:
    if count <= 0:
        return []
    candidates = list({f"{row['session_id']}:{row['frame_id']}": row for row in candidates}.values())
    rng.shuffle(candidates)
    result = []
    for gap_ns in (1_000_000_000, 500_000_000, 0):
        for candidate in candidates:
            case_id = f"{candidate['session_id']}:{candidate['frame_id']}"
            if any(case_id == f"{row['session_id']}:{row['frame_id']}" for row in selected + result):
                continue
            if all(
                candidate["session_id"] != other["session_id"]
                or abs(
                    int(candidate["observation_timestamp_ns"])
                    - int(other["observation_timestamp_ns"])
                )
                >= gap_ns
                for other in selected + result
            ):
                result.append(candidate)
            if len(result) == count:
                return result
    raise ValueError(f"could select only {len(result)} of {count} candidates")


def balanced_sample(
    manifest_rows: list[dict], hints: list[dict], *, count: int, seed: int,
    excluded_case_ids: set[str] | None = None,
) -> list[dict]:
    rng = random.Random(seed)
    routes = sorted({row["route_id"] for row in manifest_rows})
    per_route, extra_cases = divmod(count, len(routes))
    excluded_case_ids = excluded_case_ids or set()
    manifest_rows = [row for row in manifest_rows if f"{row['session_id']}:{row['frame_id']}" not in excluded_case_ids]
    seed_rows = seed_neighborhoods(manifest_rows, hints)
    selected = []
    for route_index, route in enumerate(routes):
        route_count = per_route + (1 if route_index < extra_cases else 0)
        route_seeds = [row for row in seed_rows if row["route_id"] == route]
        seed_count = min(100, route_count)
        selected.extend(spaced_take(route_seeds, seed_count, rng, selected))
        random_pool = [row for row in manifest_rows if row["route_id"] == route]
        selected.extend(spaced_take(random_pool, route_count - seed_count, rng, selected))
    rng.shuffle(selected)
    return selected


def build_queue(
    manifest: Path, hint_labels: list[Path], queue_path: Path, *, count: int, seed: int,
    context_steps: int, excluded_case_ids: set[str],
) -> list[dict]:
    manifest_rows = [row for row in read_jsonl(manifest) if row.get("valid", True)]
    hints = [label for path in hint_labels for label in read_jsonl(path)]
    by_session = collections.defaultdict(list)
    for row in manifest_rows:
        by_session[row["session_id"]].append(row)
    for rows in by_session.values():
        rows.sort(key=lambda row: int(row["frame_id"]))
    if context_steps > 1:
        eligible = []
        for row in manifest_rows:
            rows = by_session[row["session_id"]]
            end = next(i for i, candidate in enumerate(rows) if candidate["frame_id"] == row["frame_id"])
            context = rows[max(0, end - context_steps + 1):end + 1]
            if len(context) == context_steps and all(
                int(next_row["frame_id"]) == int(previous["frame_id"]) + 1
                for previous, next_row in zip(context, context[1:])
            ):
                eligible.append(row)
        manifest_rows = eligible
    selected = balanced_sample(
        manifest_rows, hints, count=count, seed=seed, excluded_case_ids=excluded_case_ids
    )
    asset_dir = queue_path.parent / f"{queue_path.stem}-cards"
    cases = []
    for index, row in enumerate(selected, start=1):
        session_rows = by_session[row["session_id"]]
        end = next(i for i, candidate in enumerate(session_rows) if candidate["frame_id"] == row["frame_id"])
        context = session_rows[max(0, end - context_steps + 1):end + 1]
        if len(context) < context_steps:
            continue
        tile_width, tile_height = 256, 144
        columns = 5
        montage = Image.new("RGB", (columns * tile_width, ((context_steps + columns - 1) // columns) * tile_height), "black")
        for frame_index, frame in enumerate(context):
            with Image.open(frame["absolute_file"]) as image:
                tile = mask_minimap(image).resize((tile_width, tile_height), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(tile)
            color = "red" if frame_index == len(context) - 1 else "white"
            draw.rectangle((1, 1, tile_width - 2, tile_height - 2), outline=color, width=4 if frame_index == len(context) - 1 else 1)
            draw.text((6, 6), f"-{len(context) - 1 - frame_index}", fill=color)
            montage.paste(tile, ((frame_index % columns) * tile_width, (frame_index // columns) * tile_height))
        card_path = asset_dir / f"{index:03d}.jpg"
        card_path.parent.mkdir(parents=True, exist_ok=True)
        montage.save(card_path, quality=90, optimize=True)
        cases.append(
            {
                "case_id": f"{row['session_id']}:{row['frame_id']}",
                "session_id": row["session_id"],
                "route_id": row["route_id"],
                "frame_id": row["frame_id"],
                "observation_timestamp_ns": row["observation_timestamp_ns"],
                "context_steps": context_steps,
                "context_frame_ids": [frame["frame_id"] for frame in context],
                "input_contract": "causal past frames only; minimap masked; no actions or future frames",
                "card": str(card_path.resolve()),
            }
        )
    write_json(
        queue_path,
        {
            "purpose": "Screen-only visual branch affordance, independent of navigation intent.",
            "input_contract": "Current full screen with the minimap blacked out; no future frames or actions.",
            "question": "What is visibly drivable now?",
            "label_definitions": LABEL_DEFINITIONS,
            "sampling": (
                "Route-balanced. Per route: 100 frames around prior route-hint maneuver labels plus "
                "random current frames. Prior route labels are hidden from the reviewer."
            ),
            "seed": seed,
            "cases": cases,
        },
    )
    return cases


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def append_answer(path: Path, case: dict, answer: str) -> None:
    record = {
        "case_id": case["case_id"],
        "session_id": case["session_id"],
        "route_id": case["route_id"],
        "frame_id": case["frame_id"],
        "observation_timestamp_ns": case["observation_timestamp_ns"],
        "context_steps": case.get("context_steps", 1),
        "context_frame_ids": case.get("context_frame_ids", [case["frame_id"]]),
        "input_contract": case.get("input_contract", "current screen only; minimap masked; no actions or future frames"),
        "human_branch_affordance": answer,
        "label_contract": "screen_only_branch_affordance_v1",
        "answered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class BranchReviewController(NSObject):
    def initWithCases_output_(self, cases: list[dict], output: Path):
        self = objc.super(BranchReviewController, self).init()
        if self is None:
            return None
        self.cases, self.output, self.index = cases, output, 0
        return self

    def build_window(self) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        width, height = min(1100, screen.size.width - 40), min(780, screen.size.height - 40)
        origin_x = screen.origin.x + (screen.size.width - width) / 2
        origin_y = screen.origin.y + (screen.size.height - height) / 2
        style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(origin_x, origin_y, width, height), style, NSBackingStoreBuffered, False
        )
        self.window.setTitle_("WD2 screen-only branch affordance review")
        content = self.window.contentView()
        self.prompt = NSTextField.labelWithString_("Co je v obrazu právě bezpečně průjezdné?")
        self.prompt.setFrame_(NSMakeRect(15, height - 38, width - 30, 25))
        self.prompt.setAlignment_(NSTextAlignmentCenter)
        self.prompt.setFont_(NSFont.boldSystemFontOfSize_(17))
        content.addSubview_(self.prompt)
        self.status = NSTextField.labelWithString_("")
        self.status.setFrame_(NSMakeRect(15, height - 64, width - 30, 20))
        self.status.setAlignment_(NSTextAlignmentCenter)
        content.addSubview_(self.status)
        self.image_view = NSImageView.alloc().initWithFrame_(NSMakeRect(18, 91, width - 36, height - 160))
        self.image_view.setImageScaling_(2)
        content.addSubview_(self.image_view)
        gap = 7
        button_width = (width - 36 - gap * (len(CHOICES) - 1)) / len(CHOICES)
        for index, (answer, title, key) in enumerate(CHOICES):
            button = NSButton.alloc().initWithFrame_(
                NSMakeRect(18 + index * (button_width + gap), 29, button_width, 45)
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
            self.prompt.setStringValue_("Hotovo — všechny odpovědi jsou uložené.")
            self.status.setStringValue_(str(self.output))
            print(json.dumps({"status": "complete", "output": str(self.output)}))
            NSApp.terminate_(None)
            return
        case = self.cases[self.index]
        self.image_view.setImage_(NSImage.alloc().initWithContentsOfFile_(case["card"]))
        self.status.setStringValue_(f"Případ {self.index + 1} z {len(self.cases)}  •  W / A / D / X / V / S")

    def answer_(self, sender) -> None:
        if self.index >= len(self.cases):
            return
        append_answer(self.output, self.cases[self.index], str(sender.representedObject()))
        self.index += 1
        self.show_case()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hint-labels", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=509)
    parser.add_argument("--context-steps", type=int, default=1, help="Causal frames shown per card; 15 is 2 seconds at 7.5 Hz.")
    parser.add_argument("--exclude-labels", type=Path, action="append", default=[])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    queue_path = args.output.with_suffix(".queue.json")
    if queue_path.exists():
        cases = json.loads(queue_path.read_text(encoding="utf-8"))["cases"]
    else:
        excluded = {
            row["case_id"] for path in args.exclude_labels for row in read_jsonl(path)
        }
        cases = build_queue(
            args.manifest,
            args.hint_labels,
            queue_path,
            count=args.count,
            seed=args.seed,
            context_steps=args.context_steps,
            excluded_case_ids=excluded,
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
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
