#!/usr/bin/env python3
"""Prepare and run a blinded temporal review of rare braking cases on macOS."""

from __future__ import annotations

import argparse
import collections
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

from wd2_controller.data import read_jsonl


LABEL_CONTRACT = "braking_temporal_relabel_v1"
REVIEW_STAGES = (
    (
        "human_brake_necessity",
        "Je v označeném okamžiku brzdění potřeba?",
        (
            ("required", "[1] Nutné", "1"),
            ("optional", "[2] Volitelné", "2"),
            ("no_brake", "[3] Nebrzdit", "3"),
            ("uncertain", "[4] Nejasné", "4"),
        ),
    ),
    (
        "human_brake_phase",
        "Jaká fáze brzdění patří do označeného okamžiku?",
        (
            ("onset", "[1] Začátek", "1"),
            ("continuation", "[2] Držení", "2"),
            ("release", "[3] Uvolnění", "3"),
            ("uncertain", "[4] Nejasné", "4"),
        ),
    ),
    (
        "human_visual_cue",
        "Co nejlépe vysvětluje toto rozhodnutí (brzdit / nebrzdit)?",
        (
            ("visible_hazard", "[1] Překážka / riziko", "1"),
            ("road_geometry", "[2] Geometrie / prostor", "2"),
            ("traffic", "[3] Provoz", "3"),
            ("multiple", "[4] Více podnětů", "4"),
            ("no_brake_reason", "[5] Bez důvodu brzdit", "5"),
            ("no_visible_cue", "[6] Nic viditelného", "6"),
        ),
    ),
    (
        "human_action_interaction",
        "S čím se má brzda v označeném okamžiku kombinovat?",
        (
            ("brake_only", "[1] Jen brzda", "1"),
            ("brake_and_steer", "[2] Brzda + řízení", "2"),
            ("brake_and_throttle", "[3] Brzda + plyn", "3"),
            ("brake_steer_throttle", "[4] Všechny tři", "4"),
            ("uncertain", "[5] Nejasné", "5"),
        ),
    ),
)
LABEL_VALUES = {
    field: {value for value, _, _ in choices}
    for field, _, choices in REVIEW_STAGES
}
LABEL_VALUES["human_brake_phase"].add("no_brake")
LABEL_VALUES["human_action_interaction"].add("no_brake")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def deduplicate_cases(cases: list[dict]) -> list[dict]:
    """Merge mining-category duplicates without leaking them into the UI."""
    merged: dict[str, dict] = {}
    for case in cases:
        case_id = str(case["case_id"])
        if case_id not in merged:
            merged[case_id] = {
                **case,
                "audit_reasons": [str(case["reason"])],
            }
        elif case["reason"] not in merged[case_id]["audit_reasons"]:
            merged[case_id]["audit_reasons"].append(str(case["reason"]))
    return sorted(
        merged.values(),
        key=lambda case: (
            str(case["split_group_id"]),
            str(case["session_id"]),
            int(case["control_timestamp_ns"]),
        ),
    )


def context_rows(session_rows: list[dict], frame_id: int, radius: int) -> list[dict]:
    positions = {
        int(row["frame_id"]): index
        for index, row in enumerate(session_rows)
    }
    if frame_id not in positions:
        raise ValueError(f"frame {frame_id} is absent from the review manifest")
    center = positions[frame_id]
    start, end = center - radius, center + radius + 1
    if start < 0 or end > len(session_rows):
        raise ValueError(f"frame {frame_id} lacks a full +/-{radius}-tick context")
    rows = session_rows[start:end]
    expected = list(range(frame_id - radius, frame_id + radius + 1))
    actual = [int(row["frame_id"]) for row in rows]
    if actual != expected:
        raise ValueError(f"frame {frame_id} has non-contiguous context: {actual}")
    return rows


def draw_card(rows: list[dict], center_frame_id: int, output: Path) -> None:
    tile_width, tile_height = 320, 180
    columns = 4
    card_rows = (len(rows) + columns - 1) // columns
    header_height, caption_height = 58, 24
    card = Image.new(
        "RGB",
        (columns * tile_width, header_height + card_rows * (tile_height + caption_height)),
        (12, 14, 18),
    )
    draw = ImageDraw.Draw(card)
    font = ImageFont.load_default()
    draw.text(
        (card.width // 2, 20),
        "TEMPORAL BRAKING REVIEW",
        fill=(255, 188, 66),
        font=font,
        anchor="mm",
    )
    draw.text(
        (card.width // 2, 40),
        "Červený rám = hodnocený okamžik; modelové skóre a akce jsou skryté",
        fill=(190, 198, 212),
        font=font,
        anchor="mm",
    )
    for index, row in enumerate(rows):
        frame_id = int(row["frame_id"])
        with Image.open(row["absolute_file"]) as source:
            tile = source.convert("RGB").resize(
                (tile_width, tile_height), Image.Resampling.LANCZOS
            )
        tile_draw = ImageDraw.Draw(tile)
        is_center = frame_id == center_frame_id
        colour = (238, 72, 72) if is_center else (120, 130, 145)
        tile_draw.rectangle(
            (1, 1, tile_width - 2, tile_height - 2),
            outline=colour,
            width=5 if is_center else 1,
        )
        x = index % columns * tile_width
        y = header_height + index // columns * (tile_height + caption_height)
        card.paste(tile, (x, y))
        relative_tick = frame_id - center_frame_id
        draw.text(
            (x + tile_width // 2, y + tile_height + caption_height // 2),
            f"tick {relative_tick:+d}",
            fill=colour if is_center else (190, 198, 212),
            font=font,
            anchor="mm",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    card.save(output, quality=90, optimize=True)


def build_review_queue(
    source_queue: Path,
    manifest: Path,
    queue_path: Path,
    *,
    context_radius: int,
) -> list[dict]:
    source = json.loads(source_queue.read_text(encoding="utf-8"))
    cases = deduplicate_cases(source["cases"])
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in read_jsonl(manifest):
        if row.get("valid", True):
            by_session[str(row["session_id"])].append(row)
    for rows in by_session.values():
        rows.sort(key=lambda row: int(row["frame_id"]))

    asset_dir = queue_path.parent / f"{queue_path.stem}-cards"
    review_cases = []
    skipped = []
    for case in cases:
        try:
            rows = context_rows(
                by_session[str(case["session_id"])],
                int(case["frame_id"]),
                context_radius,
            )
        except (KeyError, ValueError) as error:
            skipped.append({"case_id": case["case_id"], "reason": str(error)})
            continue
        card_path = asset_dir / f"{len(review_cases) + 1:03d}.jpg"
        draw_card(rows, int(case["frame_id"]), card_path)
        review_cases.append(
            {
                "case_id": case["case_id"],
                "session_id": case["session_id"],
                "split_group_id": case["split_group_id"],
                "frame_id": case["frame_id"],
                "control_timestamp_ns": case["control_timestamp_ns"],
                "context_radius_ticks": context_radius,
                "context_frame_ids": [row["frame_id"] for row in rows],
                "context_timestamps_ns": [
                    row["observation_timestamp_ns"] for row in rows
                ],
                "input_contract": (
                    "symmetric offline temporal context; full model-visible screen; "
                    "no model scores, predictions, target actions, or raw actions shown"
                ),
                "audit_reasons": sorted(case["audit_reasons"]),
                "card": str(card_path.resolve()),
            }
        )
    write_json(
        queue_path,
        {
            "status": "offline_temporal_braking_review_queue",
            "label_contract": LABEL_CONTRACT,
            "source_queue": str(source_queue.resolve()),
            "manifest": str(manifest.resolve()),
            "source_entries": len(source["cases"]),
            "unique_source_cases": len(cases),
            "prepared_cases": len(review_cases),
            "skipped_cases": skipped,
            "grouping_contract": (
                "split_group_id is retained on every case; analysis must report "
                "groups separately and must not randomly split temporal neighbors"
            ),
            "blinding_contract": (
                "audit reasons remain in queue metadata but are never rendered in "
                "the reviewer; scores, predictions, and actions are hidden"
            ),
            "label_definitions": {
                "human_brake_necessity": {
                    "required": "Braking is necessary for safe progress.",
                    "optional": "Braking is defensible but continuing is also safe.",
                    "no_brake": "Braking is not warranted at the marked moment.",
                    "uncertain": "The temporal visual context is insufficient.",
                },
                "human_brake_phase": {
                    "onset": "Braking should begin at the marked moment.",
                    "continuation": "An already-started brake should remain active.",
                    "release": "The brake should be released at the marked moment.",
                    "no_brake": "No braking phase applies.",
                    "uncertain": "The correct phase cannot be determined.",
                },
                "human_visual_cue": {
                    "visible_hazard": "A blocking obstacle or immediate collision risk.",
                    "road_geometry": "Road shape, curvature, junction, or clearance.",
                    "traffic": "Moving or parked traffic is the main cue.",
                    "multiple": "Multiple visible cue types jointly matter.",
                    "no_brake_reason": "The scene visibly supports continuing without braking.",
                    "no_visible_cue": "No visually recoverable cue is present.",
                    "uncertain": "The cue type cannot be determined.",
                },
                "human_action_interaction": {
                    "brake_only": "Brake without steering or throttle.",
                    "brake_and_steer": "Brake while steering.",
                    "brake_and_throttle": "Brake/reverse overlaps throttle intent.",
                    "brake_steer_throttle": "All three controls interact.",
                    "no_brake": "No brake interaction applies.",
                    "uncertain": "The intended interaction cannot be determined.",
                },
            },
            "cases": review_cases,
        },
    )
    return review_cases


def validate_answer(answer: dict) -> list[str]:
    errors = []
    for field, allowed in LABEL_VALUES.items():
        if answer.get(field) not in allowed:
            errors.append(f"{field}={answer.get(field)!r} is invalid")
    necessity = answer.get("human_brake_necessity")
    if necessity == "no_brake":
        for field in ("human_brake_phase", "human_action_interaction"):
            if answer.get(field) != "no_brake":
                errors.append(f"{field} must be no_brake when necessity is no_brake")
    elif necessity in {"required", "optional"}:
        for field in ("human_brake_phase", "human_action_interaction"):
            if answer.get(field) == "no_brake":
                errors.append(f"{field} cannot be no_brake when braking applies")
    return errors


def append_answer(path: Path, case: dict, labels: dict[str, str]) -> None:
    record = {
        key: case[key]
        for key in (
            "case_id",
            "session_id",
            "split_group_id",
            "frame_id",
            "control_timestamp_ns",
            "context_radius_ticks",
            "context_frame_ids",
            "context_timestamps_ns",
            "input_contract",
            "audit_reasons",
        )
    }
    record.update(labels)
    record["label_contract"] = LABEL_CONTRACT
    record["answered_at_utc"] = datetime.now(timezone.utc).isoformat()
    errors = validate_answer(record)
    if errors:
        raise ValueError("; ".join(errors))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def validate_label_file(path: Path, known_case_ids: set[str] | None = None) -> dict:
    rows = read_jsonl(path)
    errors = []
    seen = set()
    for line_number, row in enumerate(rows, start=1):
        case_id = row.get("case_id")
        if case_id in seen:
            errors.append(f"line {line_number}: duplicate case_id {case_id}")
        seen.add(case_id)
        if known_case_ids is not None and case_id not in known_case_ids:
            errors.append(f"line {line_number}: unknown case_id {case_id}")
        if row.get("label_contract") != LABEL_CONTRACT:
            errors.append(f"line {line_number}: wrong label_contract")
        errors.extend(
            f"line {line_number}: {error}"
            for error in validate_answer(row)
        )
    return {"rows": len(rows), "valid": not errors, "errors": errors}


class BrakingReviewController(NSObject):
    def initWithCases_output_(self, cases: list[dict], output: Path):
        self = objc.super(BrakingReviewController, self).init()
        if self is None:
            return None
        self.cases, self.output = cases, output
        self.index, self.stage_index = 0, 0
        self.labels: dict[str, str] = {}
        return self

    def build_window(self) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        width = min(1320, screen.size.width - 30)
        height = min(900, screen.size.height - 30)
        x = screen.origin.x + (screen.size.width - width) / 2
        y = screen.origin.y + (screen.size.height - height) / 2
        style = (
            NSWindowStyleMaskTitled
            | NSWindowStyleMaskClosable
            | NSWindowStyleMaskMiniaturizable
        )
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, width, height),
            style,
            NSBackingStoreBuffered,
            False,
        )
        self.window.setTitle_("WD2 temporal braking review")
        content = self.window.contentView()
        self.prompt = NSTextField.labelWithString_("")
        self.prompt.setFrame_(NSMakeRect(15, height - 38, width - 30, 25))
        self.prompt.setAlignment_(NSTextAlignmentCenter)
        self.prompt.setFont_(NSFont.boldSystemFontOfSize_(17))
        content.addSubview_(self.prompt)
        self.status = NSTextField.labelWithString_("")
        self.status.setFrame_(NSMakeRect(15, height - 64, width - 30, 20))
        self.status.setAlignment_(NSTextAlignmentCenter)
        content.addSubview_(self.status)
        self.image_view = NSImageView.alloc().initWithFrame_(
            NSMakeRect(15, 90, width - 30, height - 160)
        )
        self.image_view.setImageScaling_(2)
        content.addSubview_(self.image_view)
        self.buttons = []
        gap, max_buttons = 8, 6
        button_width = (width - 30 - gap * (max_buttons - 1)) / max_buttons
        for index in range(max_buttons):
            button = NSButton.alloc().initWithFrame_(
                NSMakeRect(15 + index * (button_width + gap), 28, button_width, 44)
            )
            button.setBezelStyle_(NSBezelStyleRounded)
            button.setTarget_(self)
            button.setAction_("answer:")
            content.addSubview_(button)
            self.buttons.append(button)
        self.show_stage()
        self.window.makeKeyAndOrderFront_(None)

    def show_stage(self) -> None:
        if self.index >= len(self.cases):
            self.image_view.setImage_(None)
            self.prompt.setStringValue_("Hotovo — všechny odpovědi jsou uložené.")
            self.status.setStringValue_(str(self.output))
            print(json.dumps({"status": "complete", "output": str(self.output)}))
            NSApp.terminate_(None)
            return
        case = self.cases[self.index]
        self.image_view.setImage_(
            NSImage.alloc().initWithContentsOfFile_(case["card"])
        )
        field, question, choices = REVIEW_STAGES[self.stage_index]
        self.prompt.setStringValue_(question)
        self.status.setStringValue_(
            f"Případ {self.index + 1}/{len(self.cases)} • otázka "
            f"{self.stage_index + 1}/{len(REVIEW_STAGES)}"
        )
        for index, button in enumerate(self.buttons):
            if index >= len(choices):
                button.setHidden_(True)
                continue
            value, title, key = choices[index]
            button.setHidden_(False)
            button.setTitle_(title)
            button.setKeyEquivalent_(key)
            button.setRepresentedObject_(f"{field}:{value}")

    def answer_(self, sender) -> None:
        field, value = str(sender.representedObject()).split(":", 1)
        self.labels[field] = value
        if field == "human_brake_necessity" and value in {"no_brake", "uncertain"}:
            automatic = "no_brake" if value == "no_brake" else "uncertain"
            self.labels["human_brake_phase"] = automatic
            self.labels["human_action_interaction"] = automatic
            self.stage_index = 2
        elif (
            field == "human_visual_cue"
            and self.labels.get("human_brake_necessity") in {"no_brake", "uncertain"}
        ):
            self.stage_index = len(REVIEW_STAGES)
        else:
            self.stage_index += 1
        if self.stage_index >= len(REVIEW_STAGES):
            append_answer(self.output, self.cases[self.index], self.labels)
            self.index += 1
            self.stage_index = 0
            self.labels = {}
        self.show_stage()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-queue", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-radius", type=int, default=5)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild-queue", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    queue_path = args.output.with_suffix(".queue.json")
    if queue_path.exists() and not args.rebuild_queue:
        cases = json.loads(queue_path.read_text(encoding="utf-8"))["cases"]
    else:
        cases = build_review_queue(
            args.source_queue,
            args.manifest,
            queue_path,
            context_radius=args.context_radius,
        )
    known_case_ids = {case["case_id"] for case in cases}
    if args.validate_only:
        result = validate_label_file(args.output, known_case_ids)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["valid"] else 1)
    completed = (
        {row["case_id"] for row in read_jsonl(args.output)}
        if args.output.exists()
        else set()
    )
    remaining = [case for case in cases if case["case_id"] not in completed]
    print(
        json.dumps(
            {
                "queue": str(queue_path),
                "cases": len(cases),
                "completed": len(completed),
                "remaining": len(remaining),
            }
        )
    )
    if args.prepare_only:
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = BrakingReviewController.alloc().initWithCases_output_(
        remaining, args.output
    )
    controller.build_window()
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
