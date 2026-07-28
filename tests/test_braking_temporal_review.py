from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "braking_temporal_review.py"
SPEC = importlib.util.spec_from_file_location("braking_temporal_review", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_deduplicate_cases_retains_all_audit_reasons() -> None:
    common = {
        "case_id": "session:10",
        "session_id": "session",
        "split_group_id": "route",
        "frame_id": 10,
        "control_timestamp_ns": 100,
    }
    result = MODULE.deduplicate_cases(
        [
            {**common, "reason": "false brake"},
            {**common, "reason": "hard negative"},
        ]
    )
    assert len(result) == 1
    assert result[0]["audit_reasons"] == ["false brake", "hard negative"]


def test_context_rows_requires_full_contiguous_window() -> None:
    rows = [{"frame_id": value} for value in range(7)]
    assert [row["frame_id"] for row in MODULE.context_rows(rows, 3, 2)] == [
        1,
        2,
        3,
        4,
        5,
    ]


def test_validate_answer_enforces_no_brake_consistency() -> None:
    valid = {
        "human_brake_necessity": "no_brake",
        "human_brake_phase": "no_brake",
        "human_visual_cue": "traffic",
        "human_action_interaction": "no_brake",
    }
    assert MODULE.validate_answer(valid) == []
    invalid = {**valid, "human_brake_phase": "onset"}
    assert "must be no_brake" in MODULE.validate_answer(invalid)[0]


def test_validate_answer_accepts_required_brake_labels() -> None:
    answer = {
        "human_brake_necessity": "required",
        "human_brake_phase": "onset",
        "human_visual_cue": "visible_hazard",
        "human_action_interaction": "brake_and_steer",
    }
    assert MODULE.validate_answer(answer) == []
