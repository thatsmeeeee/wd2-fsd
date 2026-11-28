#!/usr/bin/env python3
"""Native macOS reviewer for the V9 missed-steering-onset queue."""

from __future__ import annotations

import argparse
import json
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
from PIL import Image, ImageDraw, ImageFont


CHOICES = (
    ("visually_anticipatable", "[V] Visible cue", "v"),
    ("route_or_minimap_dependent", "[R] Route / minimap", "r"),
    ("label_timing_or_tap_artifact", "[L] Label / tap", "l"),
    ("ambiguous_or_occluded", "[U] Unclear", "u"),
)
OFFSETS_MS = (-2000, -1200, -400, 0, 400, 800)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def card_path(queue_path: Path, case_id: str) -> Path:
    return queue_path.parent / f"{queue_path.stem}-cards" / f"{case_id}.jpg"


def nearest_frame(case: dict, offset_ms: int) -> dict:
    return min(case["context_frames"], key=lambda frame: abs(int(frame["relative_ms"]) - offset_ms))


def draw_card(case: dict, output: Path) -> None:
    cell_width, scene_height, columns = 480, 270, 3
    caption_height, header_height = 30, 88
    card = Image.new("RGB", (columns * cell_width, header_height + 2 * (scene_height + caption_height)), (12, 14, 18))
    draw = ImageDraw.Draw(card)
    font = ImageFont.load_default()
    direction = case.get("direction", "segment").upper()
    title = case.get("card_title", f"MISSED {direction} STEERING ONSET")
    draw.text((card.width // 2, 19), title, fill=(255, 190, 77), font=font, anchor="mm")
    draw.text(
        (card.width // 2, 45),
        case.get("card_prompt", "Review the scene sequence: was there an observable reason to turn before t = 0?"),
        fill="white",
        font=font,
        anchor="mm",
    )
    draw.text(
        (card.width // 2, 68),
        case.get("card_help", "V visible cue  ·  R route/minimap  ·  L label/tap  ·  U unclear"),
        fill=(165, 174, 190),
        font=font,
        anchor="mm",
    )
    for index, offset_ms in enumerate(case.get("card_offsets_ms", OFFSETS_MS)):
        frame = nearest_frame(case, offset_ms)
        with Image.open(frame["absolute_file"]) as source:
            scene = source.convert("RGB").resize((cell_width, scene_height), Image.Resampling.LANCZOS)
        column, row = index % columns, index // columns
        x, y = column * cell_width, header_height + row * (scene_height + caption_height)
        card.paste(scene, (x, y))
        draw.rectangle((x, y + scene_height, x + cell_width, y + scene_height + caption_height), fill=(20, 23, 30))
        colour = (255, 190, 77) if int(frame["relative_ms"]) == 0 else (138, 203, 255)
        draw.text(
            (x + cell_width // 2, y + scene_height + caption_height // 2),
            f"t {int(frame['relative_ms']) / 1000:+.2f} s",
            fill=colour,
            font=font,
            anchor="mm",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    card.save(output, quality=90, optimize=True)


def prepare_cards(queue_path: Path, cases: list[dict]) -> None:
    for index, case in enumerate(cases, start=1):
        output = card_path(queue_path, case["case_id"])
        if not output.exists():
            draw_card(case, output)
        if index % 20 == 0 or index == len(cases):
            print(f"prepared {index}/{len(cases)} cards", flush=True)


def append_answer(path: Path, case: dict, category: str) -> None:
    record = {
        "case_id": case["case_id"],
        "session_id": case["session_id"],
        "split_group_id": case["split_group_id"],
        "route_id": case["route_id"],
        "direction": case.get("direction"),
        "target_control_timestamp_ns": case.get("target_control_timestamp_ns"),
        "target_replay_frame_id": case.get("target_replay_frame_id"),
        "target_source_frame_id": case.get("target_source_frame_id"),
        "review_category": category,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class ReviewController(NSObject):
    def initWithCases_queue_output_choices_title_prompt_(self, cases: list[dict], queue_path: Path, output: Path, choices: tuple, title: str, prompt: str):
        self = objc.super(ReviewController, self).init()
        if self is None:
            return None
        self.cases = cases
        self.queue_path = queue_path
        self.output = output
        self.choices = choices
        self.title = title
        self.prompt_text = prompt
        self.index = 0
        return self

    def build_window(self) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        width = min(1500, screen.size.width - 40)
        height = min(900, screen.size.height - 40)
        origin_x = screen.origin.x + (screen.size.width - width) / 2
        origin_y = screen.origin.y + (screen.size.height - height) / 2
        style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(origin_x, origin_y, width, height), style, NSBackingStoreBuffered, False
        )
        self.window.setTitle_(self.title)
        content = self.window.contentView()
        self.prompt = NSTextField.labelWithString_(self.prompt_text)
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
        button_width = (width - 36 - gap * (len(self.choices) - 1)) / len(self.choices)
        for index, (category, title, key) in enumerate(self.choices):
            button = NSButton.alloc().initWithFrame_(NSMakeRect(18 + index * (button_width + gap), 29, button_width, 45))
            button.setTitle_(title)
            button.setBezelStyle_(NSBezelStyleRounded)
            button.setTarget_(self)
            button.setAction_("answer:")
            button.setRepresentedObject_(category)
            button.setKeyEquivalent_(key)
            content.addSubview_(button)
        self.show_case()
        self.window.makeKeyAndOrderFront_(None)

    def show_case(self) -> None:
        if self.index >= len(self.cases):
            self.image_view.setImage_(None)
            self.prompt.setStringValue_("Complete — your append-only review file is saved.")
            self.status.setStringValue_(str(self.output))
            return
        case = self.cases[self.index]
        self.image_view.setImage_(NSImage.alloc().initWithContentsOfFile_(str(card_path(self.queue_path, case["case_id"]))))
        self.status.setStringValue_(f"Case {self.index + 1} of {len(self.cases)}  •  " + " / ".join(choice[2].upper() for choice in self.choices))

    def answer_(self, sender) -> None:
        if self.index >= len(self.cases):
            return
        append_answer(self.output, self.cases[self.index], str(sender.representedObject()))
        self.index += 1
        self.show_case()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queue",
        type=Path,
        default=Path("artifacts/experiments/v9-dinov3-foundation-seed23/v9-onset-review-queue.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/annotations/v9-onset-human-review.jsonl"),
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    queue = read_json(args.queue)
    cases = queue["cases"]
    choices = tuple(tuple(choice) for choice in queue.get("review_choices", CHOICES))
    title = queue.get("app_title", "WD2 V9 steering-onset review")
    prompt = queue.get("app_prompt", "Why did V9 miss this steering onset?")
    prepare_cards(args.queue, cases)
    completed = {row["case_id"] for row in read_jsonl(args.output)}
    remaining = [case for case in cases if case["case_id"] not in completed]
    print(json.dumps({"queue": str(args.queue), "cases": len(cases), "remaining": len(remaining), "output": str(args.output)}))
    if args.prepare_only:
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = ReviewController.alloc().initWithCases_queue_output_choices_title_prompt_(
        remaining, args.queue, args.output, choices, title, prompt
    )
    controller.build_window()
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
