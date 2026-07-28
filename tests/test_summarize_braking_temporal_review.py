from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "summarize_braking_temporal_review.py"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_braking_temporal_review", SCRIPT
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def label(case_id: str, necessity: str, cue: str = "traffic") -> dict:
    no_brake = necessity == "no_brake"
    return {
        "case_id": case_id,
        "human_brake_necessity": necessity,
        "human_brake_phase": "no_brake" if no_brake else "onset",
        "human_visual_cue": cue,
        "human_action_interaction": "no_brake" if no_brake else "brake_only",
    }


def test_summary_requires_complete_unique_labels() -> None:
    queue = {
        "cases": [
            {
                "case_id": "a",
                "split_group_id": "route-1",
                "audit_reasons": ["predicted brake on non-brake label"],
            },
            {
                "case_id": "b",
                "split_group_id": "route-2",
                "audit_reasons": ["labeled brake onset"],
            },
        ]
    }
    report = MODULE.summarize(
        queue,
        [label("a", "no_brake"), label("b", "required")],
    )
    assert report["status"] == "ready_for_human_v9_decision"
    assert report["coverage"]["remaining_cases"] == 0
    assert report["decision_slices"] == {
        "braking_applies": 1,
        "supervised_visual_temporal_candidates": 1,
        "braking_applies_but_no_visible_cue": 0,
        "confirmed_false_brakes": 1,
    }
    assert set(report["by_split_group"]) == {"route-1", "route-2"}


def test_summary_flags_duplicates_and_missing_cases() -> None:
    queue = {
        "cases": [
            {
                "case_id": "a",
                "split_group_id": "route-1",
                "audit_reasons": ["hard negative"],
            },
            {
                "case_id": "b",
                "split_group_id": "route-2",
                "audit_reasons": ["onset"],
            },
        ]
    }
    report = MODULE.summarize(
        queue,
        [label("a", "required"), label("a", "optional"), label("unknown", "required")],
    )
    assert report["status"] == "labels_incomplete_or_invalid"
    assert report["coverage"]["remaining_cases"] == 1
    assert report["coverage"]["duplicate_label_case_ids"] == ["a"]
    assert report["coverage"]["unknown_label_case_ids"] == ["unknown"]
