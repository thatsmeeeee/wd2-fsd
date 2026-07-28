#!/usr/bin/env python3
"""Build a training/audit manifest from completed intervention scenarios.

This tool never starts a recorder or sends input.  It only exposes clean-replay
human labels from scenarios that survived the scenario integrity checks; bad
attempts remain in the manifest for audit but are never training eligible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SECTIONS = ("bad_attempt", "recovery_reset", "clean_replay")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def scenario_rows(path: Path) -> tuple[list[dict], list[str]]:
    scenario_path = path / "scenario.json"
    if not scenario_path.exists():
        return [], ["missing_scenario_json"]
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    reasons: list[str] = []
    complete = scenario.get("status") == "completed"
    declared_sections = scenario.get("sections", {})
    if not complete:
        reasons.append(f"scenario_status_{scenario.get('status', 'missing')}")
    if not all(declared_sections.get(section, False) for section in SECTIONS):
        reasons.append("missing_required_section")

    result = []
    for section in SECTIONS:
        section_dir = path / section
        for label in read_jsonl(section_dir / "labels.jsonl"):
            relative_file = label.get("file")
            frame_exists = bool(relative_file and (section_dir / relative_file).exists())
            valid_frame = bool(label.get("focus_valid", True) and label.get("window_valid", True))
            training_eligible = bool(
                complete
                and scenario.get("training_eligible", False)
                and section == "clean_replay"
                and label.get("action_source") == "physical_human"
                and frame_exists
                and valid_frame
            )
            result.append({
                "scenario_id": scenario.get("scenario_id", path.name),
                "session_id": scenario.get("session_id"),
                "scenario_status": scenario.get("status"),
                "scenario_training_eligible": bool(scenario.get("training_eligible", False)),
                "section": section,
                "frame_id": label.get("timestamp_ns"),
                "frame_receipt_ts_ns": label.get("timestamp_ns"),
                "absolute_file": str((section_dir / relative_file).resolve()) if relative_file else None,
                "file": relative_file,
                "action": label.get("action"),
                "model_action": label.get("model_action"),
                "policy_action": label.get("model_action"),
                "action_source": label.get("action_source"),
                "observation": label.get("observation"),
                "visual_hash": label.get("visual_hash"),
                "confidence": label.get("confidence"),
                "is_human_action": label.get("action_source") == "physical_human",
                "is_model_action": label.get("action_source") == "model_proposed",
                "time_to_takeover_ms": label.get("time_to_takeover_ms"),
                "repeat_mistake": bool(scenario.get("repeat_mistake", False)),
                "timing_profile": scenario.get("timing_profile"),
                "collection_metadata": scenario.get("collection_metadata", {}),
                "flags": {
                    "focus_valid": label.get("focus_valid", True),
                    "window_valid": label.get("window_valid", True),
                    "duplicate_candidate": label.get("duplicate_candidate", False),
                },
                "training_eligible": training_eligible,
                "eligibility_reasons": [] if training_eligible else [
                    *reasons,
                    *( ["not_clean_replay"] if section != "clean_replay" else []),
                    *( ["not_physical_human"] if label.get("action_source") != "physical_human" else []),
                    *( ["missing_frame"] if not frame_exists else []),
                    *( ["invalid_focus_or_window"] if not valid_frame else []),
                ],
            })
    return result, reasons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing scenario_* directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eligible-only", action="store_true")
    args = parser.parse_args()

    rows: list[dict] = []
    invalid_scenarios: dict[str, list[str]] = {}
    for scenario_dir in sorted(args.root.glob("scenario_*")):
        scenario_rows_value, reasons = scenario_rows(scenario_dir)
        rows.extend(scenario_rows_value)
        if reasons:
            invalid_scenarios[scenario_dir.name] = reasons
    if args.eligible_only:
        rows = [row for row in rows if row["training_eligible"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({
        "manifest": str(args.output),
        "rows": len(rows),
        "training_eligible_rows": sum(row["training_eligible"] for row in rows),
        "invalid_scenarios": invalid_scenarios,
    }, indent=2))


if __name__ == "__main__":
    main()
