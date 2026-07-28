#!/usr/bin/env python3
# ruff: noqa: E701, E702
"""Review route intent and visible branch on the same causal screen case."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import objc
from Cocoa import (  # type: ignore[import-untyped]
    NSApp, NSApplication, NSApplicationActivationPolicyRegular, NSBackingStoreBuffered,
    NSBezelStyleRounded, NSButton, NSFont, NSImage, NSImageView, NSMakeRect, NSScreen,
    NSTextAlignmentCenter, NSTextField, NSWindow, NSWindowStyleMaskClosable,
    NSWindowStyleMaskMiniaturizable, NSWindowStyleMaskTitled, NSObject,
)
from PIL import Image, ImageDraw

from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX


ROUTE_CHOICES = (
    ("seek_left", "Route: seek left [A]", "a"),
    ("keep_road", "Route: keep road [W]", "w"),
    ("seek_right", "Route: seek right [D]", "d"),
    ("turnaround", "Route: turnaround [X]", "x"),
    ("arrived", "Route: arrived [F]", "f"),
    ("uncertain", "Route: uncertain [S]", "s"),
)
BRANCH_CHOICES = (
    ("follow_current", "Screen: follow [W]", "w"),
    ("left_branch", "Screen: left [A]", "a"),
    ("right_branch", "Screen: right [D]", "d"),
    ("multiple_complex", "Screen: complex [X]", "x"),
    ("blocked_recovery", "Screen: blocked [V]", "v"),
    ("uncertain", "Screen: uncertain [S]", "s"),
)
ANCHOR = (0.45, 0.51)


def render_cards(queue: Path, manifest: Path) -> list[dict]:
    cases = json.loads(queue.read_text(encoding="utf-8"))["cases"]
    rows = {f"{row['session_id']}:{row['frame_id']}": row for row in read_jsonl(manifest) if row.get("valid", True)}
    output_dir = queue.parent / f"{queue.stem}-paired-cards"
    rendered = []
    for index, case in enumerate(cases, start=1):
        row = rows[case["case_id"]]
        with Image.open(row["absolute_file"]) as image:
            minimap = crop_minimap(image, MINIMAP_BOX).convert("RGB").resize((360, 360), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(minimap)
        x, y = ANCHOR[0] * (minimap.width - 1), ANCHOR[1] * (minimap.height - 1)
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline="orange", width=4)
        with Image.open(case["card"]) as montage:
            montage = montage.convert("RGB")
            montage.thumbnail((900, 500), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (1280, 560), "black")
        card.paste(minimap, (20, 100))
        card.paste(montage, (380, 20))
        card_draw = ImageDraw.Draw(card)
        card_draw.text((20, 20), "ROUTE PRIOR", fill="white")
        card_draw.text((380, 530), "SCREEN CONTEXT — red frame = current t", fill="white")
        path = output_dir / f"{index:03d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        card.save(path, quality=90, optimize=True)
        rendered.append({**case, "paired_card": str(path.resolve())})
    queue.with_name(f"{queue.stem}-paired.queue.json").write_text(
        json.dumps({"input_contract": "same case_id; route minimap plus causal masked screen montage", "cases": rendered}, indent=2) + "\n",
        encoding="utf-8",
    )
    return rendered


def append_answer(path: Path, case: dict, route_hint: str, branch: str) -> None:
    record = {
        "case_id": case["case_id"], "session_id": case["session_id"], "route_id": case.get("route_id"),
        "frame_id": case["frame_id"], "observation_timestamp_ns": case["observation_timestamp_ns"],
        "human_route_hint": route_hint, "human_branch_affordance": branch,
        "route_label_contract": "vision_first_route_hint_v1", "branch_label_contract": "screen_only_branch_affordance_v1",
        "context_steps": case.get("context_steps", 15), "context_frame_ids": case.get("context_frame_ids", []),
        "answered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class PairedController(NSObject):
    def initWithCases_output_(self, cases: list[dict], output: Path):
        self = objc.super(PairedController, self).init()
        if self is None:
            return None
        self.cases, self.output, self.index, self.route_hint, self.stage = cases, output, 0, None, "route"
        return self

    def build_window(self) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        width, height = min(1360, screen.size.width - 30), min(900, screen.size.height - 30)
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(NSMakeRect(screen.origin.x + 15, screen.origin.y + 15, width, height), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable, NSBackingStoreBuffered, False)
        self.window.setTitle_("WD2 paired route + screen review")
        content = self.window.contentView()
        self.prompt = NSTextField.labelWithString_("")
        self.prompt.setFrame_(NSMakeRect(20, height - 38, width - 40, 25)); self.prompt.setAlignment_(NSTextAlignmentCenter); self.prompt.setFont_(NSFont.boldSystemFontOfSize_(17)); content.addSubview_(self.prompt)
        self.status = NSTextField.labelWithString_("")
        self.status.setFrame_(NSMakeRect(20, height - 64, width - 40, 20)); self.status.setAlignment_(NSTextAlignmentCenter); content.addSubview_(self.status)
        self.image_view = NSImageView.alloc().initWithFrame_(NSMakeRect(20, 90, width - 40, height - 165)); self.image_view.setImageScaling_(2); content.addSubview_(self.image_view)
        self.buttons = []
        self.build_buttons(content, width)
        self.show_case()
        self.window.makeKeyAndOrderFront_(None)

    def build_buttons(self, content, width: float) -> None:
        choices = ROUTE_CHOICES if self.stage == "route" else BRANCH_CHOICES
        button_width, gap = (width - 50) / 6, 5
        for index, (answer, title, key) in enumerate(choices):
            button = NSButton.alloc().initWithFrame_(NSMakeRect(20 + index * (button_width + gap), 28, button_width, 42))
            button.setTitle_(title); button.setBezelStyle_(NSBezelStyleRounded); button.setTarget_(self); button.setAction_("answer:"); button.setRepresentedObject_(answer); button.setKeyEquivalent_(key); content.addSubview_(button); self.buttons.append(button)

    def show_case(self) -> None:
        if self.index >= len(self.cases):
            self.prompt.setStringValue_("Hotovo — párové odpovědi jsou uložené."); self.status.setStringValue_(str(self.output)); self.image_view.setImage_(None); NSApp.terminate_(None); return
        case = self.cases[self.index]
        self.image_view.setImage_(NSImage.alloc().initWithContentsOfFile_(case["paired_card"]))
        self.status.setStringValue_(f"Případ {self.index + 1}/{len(self.cases)}")
        self.prompt.setStringValue_("1/2: Jaký high-level route hint má minimapa?" if self.stage == "route" else "2/2: Co je viditelně průjezdné na červeném current frame?")

    def answer_(self, sender) -> None:
        if self.index >= len(self.cases): return
        value = str(sender.representedObject())
        if self.stage == "route":
            self.route_hint, self.stage = value, "branch"
            self.build_window_buttons()
        else:
            append_answer(self.output, self.cases[self.index], self.route_hint, value)
            self.index, self.stage, self.route_hint = self.index + 1, "route", None
            self.build_window_buttons()
        self.show_case()

    def build_window_buttons(self) -> None:
        for button in self.buttons: button.removeFromSuperview()
        self.buttons = []
        self.build_buttons(self.window.contentView(), self.window.contentView().frame().size.width)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    paired_queue = args.queue.with_name(f"{args.queue.stem}-paired.queue.json")
    cases = json.loads(paired_queue.read_text(encoding="utf-8"))["cases"] if paired_queue.exists() else render_cards(args.queue, args.manifest)
    completed = {row["case_id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    remaining = [case for case in cases if case["case_id"] not in completed]
    print(json.dumps({"queue": str(paired_queue), "cases": len(cases), "remaining": len(remaining)}))
    if args.prepare_only: return
    app = NSApplication.sharedApplication(); app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = PairedController.alloc().initWithCases_output_(remaining, args.output); controller.build_window(); app.activateIgnoringOtherApps_(True); app.run()


if __name__ == "__main__": main()
