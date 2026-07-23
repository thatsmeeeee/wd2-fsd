#!/usr/bin/env python3
"""Native macOS review of whether A/D onsets represent navigation-route turns."""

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
from PIL import Image, ImageDraw, ImageFont

from wd2_controller.data import crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX


OFFSETS_SECONDS = (-2.0, -1.0, -0.27, 0.27, 0.67, 1.2)
CHOICES = (
    ("route_turn", "[R] Navigační zatáčka", "r"),
    ("local_correction", "[C] Lokální korekce", "c"),
    ("recovery", "[V] Recovery / návrat", "v"),
    ("opposite_route", "[O] Proti route", "o"),
    ("uncertain", "[S] Nejasné", "s"),
)
LABEL_DEFINITIONS = {
    "route_turn": "A/D onset zahajuje nebo udržuje zatáčku vyžadovanou navigační route.",
    "local_correction": "Krátké srovnání v pruhu; směr neurčuje navigační zatáčka.",
    "recovery": "Návrat po nárazu, smyku, vyjetí ze silnice, otočení nebo zaseknutí.",
    "opposite_route": "Onset zřetelně míří proti prvnímu lokálnímu směru modré route.",
    "uncertain": "Z dostupné sekvence nelze spolehlivě rozhodnout.",
}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def steering_active_at(events: list[dict], timestamp_ns: int) -> bool:
    state = {"a": False, "d": False}
    for event in events:
        if int(event["receipt_ts_ns"]) > timestamp_ns:
            break
        state.update({key: bool(value) for key, value in event.get("state", {}).items() if key in state})
    return state["a"] or state["d"]


def onset_candidates(manifest: Path) -> list[dict]:
    rows = [row for row in read_jsonl(manifest) if row.get("valid", True)]
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    candidates = []
    for session_id, frames in sorted(by_session.items()):
        frames.sort(key=lambda row: int(row["observation_timestamp_ns"]))
        start = int(frames[0]["observation_timestamp_ns"])
        end = int(frames[-1]["observation_timestamp_ns"])
        event_rows = read_jsonl(Path(frames[0]["session_dir"]) / "key_events.jsonl")
        event_rows.sort(key=lambda event: int(event["receipt_ts_ns"]))
        onsets = [
            (
                int(event["receipt_ts_ns"]),
                "left" if event["key"] == "A" else "right",
                int(event.get("seq", -1)),
            )
            for event in event_rows
            if event.get("event") == "down"
            and not event.get("repeat", False)
            and event.get("key") in {"A", "D"}
        ]
        tied = collections.Counter(timestamp for timestamp, _, _ in onsets)
        for timestamp, direction, sequence in onsets:
            if tied[timestamp] > 1:
                continue
            if timestamp - start < 6_000_000_000 or end - timestamp < 1_200_000_000:
                continue
            strict_history_exists = False
            for frame in frames:
                frame_timestamp = int(frame["observation_timestamp_ns"])
                if not 0 < timestamp - frame_timestamp <= 6_000_000_000:
                    continue
                if steering_active_at(event_rows, frame_timestamp):
                    continue
                if any(
                    frame_timestamp - 1_000_000_000 < earlier < frame_timestamp
                    for earlier, _, _ in onsets
                ):
                    continue
                strict_history_exists = True
                break
            if not strict_history_exists:
                continue
            candidates.append(
                {
                    "case_id": f"{session_id}:onset:{sequence}",
                    "session_id": session_id,
                    "route_id": frames[0]["route_id"],
                    "onset_timestamp_ns": timestamp,
                    "onset_direction": direction,
                    "event_sequence": sequence,
                    "frames": frames,
                }
            )
    return candidates


def balanced_sample(candidates: list[dict], *, per_stratum: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for candidate in candidates:
        buckets[(candidate["route_id"], candidate["onset_direction"])].append(candidate)
    selected = []
    for stratum, bucket in sorted(buckets.items()):
        rng.shuffle(bucket)
        chosen = []
        for candidate in bucket:
            if all(
                candidate["session_id"] != other["session_id"]
                or abs(candidate["onset_timestamp_ns"] - other["onset_timestamp_ns"])
                >= 3_000_000_000
                for other in chosen
            ):
                chosen.append(candidate)
            if len(chosen) == per_stratum:
                break
        if len(chosen) < per_stratum:
            used = {candidate["case_id"] for candidate in chosen}
            chosen.extend(candidate for candidate in bucket if candidate["case_id"] not in used)
            chosen = chosen[:per_stratum]
        if len(chosen) < per_stratum:
            raise ValueError(f"stratum {stratum} has only {len(chosen)} eligible onsets")
        selected.extend(chosen)
    rng.shuffle(selected)
    return selected


def nearest_frame(frames: list[dict], target_timestamp_ns: int) -> dict:
    return min(
        frames,
        key=lambda frame: abs(int(frame["observation_timestamp_ns"]) - target_timestamp_ns),
    )


def draw_card(case: dict, output: Path) -> list[dict]:
    cell_width, scene_height, columns, rows = 480, 270, 3, 2
    caption_height, header_height = 27, 92
    cell_height = scene_height + caption_height
    card = Image.new(
        "RGB", (columns * cell_width, header_height + rows * cell_height), (12, 14, 18)
    )
    draw = ImageDraw.Draw(card)
    font = ImageFont.load_default()
    direction = case["onset_direction"].upper()
    key = "A" if case["onset_direction"] == "left" else "D"
    draw.text(
        (card.width // 2, 20),
        f"ONSET {key} / steering {direction}",
        fill=(255, 188, 66),
        font=font,
        anchor="mm",
    )
    draw.text(
        (card.width // 2, 49),
        "Je to navigacni zatacka, lokalni korekce, recovery, nebo pohyb proti route?",
        fill="white",
        font=font,
        anchor="mm",
    )
    draw.text(
        (card.width // 2, 71),
        "Inset vlevo dole = zvetsena minimapa; oranzovy bod = zamceny anchor",
        fill=(165, 174, 190),
        font=font,
        anchor="mm",
    )
    rendered_frames = []
    for index, offset in enumerate(OFFSETS_SECONDS):
        target = case["onset_timestamp_ns"] + int(offset * 1e9)
        frame = nearest_frame(case["frames"], target)
        actual_offset = (int(frame["observation_timestamp_ns"]) - case["onset_timestamp_ns"]) / 1e9
        with Image.open(frame["absolute_file"]) as source:
            scene = source.convert("RGB")
            minimap = crop_minimap(scene, MINIMAP_BOX).convert("RGB")
        minimap_draw = ImageDraw.Draw(minimap)
        anchor_x = 0.45 * (minimap.width - 1)
        anchor_y = 0.51 * (minimap.height - 1)
        minimap_draw.ellipse(
            (anchor_x - 5, anchor_y - 5, anchor_x + 5, anchor_y + 5),
            outline="orange",
            width=3,
        )
        scene = scene.resize((cell_width, scene_height), Image.Resampling.LANCZOS)
        inset = minimap.resize((150, 175), Image.Resampling.NEAREST)
        inset_draw = ImageDraw.Draw(inset)
        inset_draw.rectangle((0, 0, inset.width - 1, inset.height - 1), outline="orange", width=3)
        scene.paste(inset, (7, scene_height - inset.height - 7))
        x = index % columns * cell_width
        y = header_height + index // columns * cell_height
        card.paste(scene, (x, y))
        colour = (138, 203, 255) if actual_offset < 0 else (255, 188, 66)
        draw.rectangle((x, y + scene_height, x + cell_width, y + cell_height), fill=(20, 23, 30))
        draw.text(
            (x + cell_width // 2, y + scene_height + caption_height // 2),
            f"t {actual_offset:+.2f} s   frame {frame['frame_id']}",
            fill=colour,
            font=font,
            anchor="mm",
        )
        rendered_frames.append(
            {
                "frame_id": frame["frame_id"],
                "observation_timestamp_ns": frame["observation_timestamp_ns"],
                "offset_seconds": actual_offset,
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    card.save(output, quality=90, optimize=True)
    return rendered_frames


def build_queue(
    manifest: Path, queue_path: Path, *, per_stratum: int, seed: int
) -> list[dict]:
    selected = balanced_sample(
        onset_candidates(manifest), per_stratum=per_stratum, seed=seed
    )
    asset_dir = queue_path.parent / f"{queue_path.stem}-cards"
    cases = []
    for index, candidate in enumerate(selected, start=1):
        card_path = asset_dir / f"{index:03d}.jpg"
        rendered_frames = draw_card(candidate, card_path)
        cases.append(
            {
                key: value
                for key, value in candidate.items()
                if key != "frames"
            }
            | {"card": str(card_path.resolve()), "rendered_frames": rendered_frames}
        )
        if index % 20 == 0:
            print(f"rendered {index}/{len(selected)}", flush=True)
    distribution = collections.Counter(
        f"{case['route_id']}:{case['onset_direction']}" for case in cases
    )
    write_json(
        queue_path,
        {
            "purpose": "Classify whether real A/D onsets are navigation-route turns or local driving corrections.",
            "sampling": "development-train only; balanced by route_id and onset direction",
            "per_stratum": per_stratum,
            "seed": seed,
            "offsets_seconds": list(OFFSETS_SECONDS),
            "label_definitions": LABEL_DEFINITIONS,
            "distribution": dict(distribution),
            "cases": cases,
        },
    )
    return cases


def append_answer(path: Path, case: dict, answer: str) -> None:
    record = {
        "case_id": case["case_id"],
        "session_id": case["session_id"],
        "route_id": case["route_id"],
        "onset_timestamp_ns": case["onset_timestamp_ns"],
        "onset_direction": case["onset_direction"],
        "event_sequence": case["event_sequence"],
        "human_onset_role": answer,
        "answered_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class OnsetReviewController(NSObject):
    def initWithCases_output_(self, cases: list[dict], output: Path):
        self = objc.super(OnsetReviewController, self).init()
        if self is None:
            return None
        self.cases = cases
        self.output = output
        self.index = 0
        return self

    def build_window(self) -> None:
        screen = NSScreen.mainScreen().visibleFrame()
        width = min(1380, screen.size.width - 40)
        height = min(850, screen.size.height - 40)
        origin_x = screen.origin.x + (screen.size.width - width) / 2
        origin_y = screen.origin.y + (screen.size.height - height) / 2
        style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(origin_x, origin_y, width, height), style, NSBackingStoreBuffered, False
        )
        self.window.setTitle_("WD2 A/D onset role audit")
        content = self.window.contentView()
        self.prompt = NSTextField.labelWithString_(
            "Proč člověk v označeném okamžiku začal řídit tímto směrem?"
        )
        self.prompt.setFrame_(NSMakeRect(15, height - 38, width - 30, 25))
        self.prompt.setAlignment_(NSTextAlignmentCenter)
        self.prompt.setFont_(NSFont.boldSystemFontOfSize_(17))
        content.addSubview_(self.prompt)
        self.status = NSTextField.labelWithString_("")
        self.status.setFrame_(NSMakeRect(15, height - 64, width - 30, 20))
        self.status.setAlignment_(NSTextAlignmentCenter)
        content.addSubview_(self.status)
        self.image_view = NSImageView.alloc().initWithFrame_(
            NSMakeRect(18, 91, width - 36, height - 160)
        )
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
        self.status.setStringValue_(
            f"Případ {self.index + 1} z {len(self.cases)}  •  R / C / V / O / S"
        )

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
    parser.add_argument("--per-stratum", type=int, default=20)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    queue_path = args.output.with_suffix(".queue.json")
    if queue_path.exists():
        cases = json.loads(queue_path.read_text(encoding="utf-8"))["cases"]
    else:
        cases = build_queue(
            args.manifest, queue_path, per_stratum=args.per_stratum, seed=args.seed
        )
    completed = {row["case_id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    remaining = [case for case in cases if case["case_id"] not in completed]
    print(
        json.dumps(
            {
                "queue": str(queue_path),
                "cases": len(cases),
                "remaining": len(remaining),
                "output": str(args.output),
            }
        )
    )
    if args.prepare_only:
        return
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = OnsetReviewController.alloc().initWithCases_output_(remaining, args.output)
    controller.build_window()
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
