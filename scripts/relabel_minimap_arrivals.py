#!/usr/bin/env python3
"""Split previous `uncertain` minimap answers into uncertainty versus arrival."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from Cocoa import NSApp, NSApplication, NSApplicationActivationPolicyRegular

from minimap_route_review import ReviewController
from wd2_controller.data import read_jsonl


CHOICES = (
    ("uncertain", "[S]  Opravdu nejasné", "s"),
    ("arrived", "[F]  Dojeli jsme / route končí", "f"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_answers = read_jsonl(args.source)
    queue_path = args.source.with_suffix(".queue.json")
    cases_by_id = {case["case_id"]: case for case in json.loads(queue_path.read_text())["cases"]}
    candidates = [
        cases_by_id[row["case_id"]]
        for row in source_answers
        if row["human_route_geometry"] == "uncertain"
    ]
    completed = {row["case_id"] for row in read_jsonl(args.output)} if args.output.exists() else set()
    remaining = [case for case in candidates if case["case_id"] not in completed]
    print(json.dumps({"source_uncertain": len(candidates), "remaining": len(remaining)}))
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyRegular)
    controller = ReviewController.alloc().initWithCases_output_choices_prompt_(
        remaining,
        args.output,
        CHOICES,
        "Bylo to opravdu nejasné, nebo jste už dojeli ke konci modré route?",
    )
    controller.build_window()
    NSApp.activateIgnoringOtherApps_(True)
    app.run()


if __name__ == "__main__":
    main()
