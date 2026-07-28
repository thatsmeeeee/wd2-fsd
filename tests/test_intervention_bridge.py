from __future__ import annotations

import json
from pathlib import Path

from wd2_controller.intervention_bridge import PolicySidecar, merge_session


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_sidecar_writes_start_tick_and_takeover(tmp_path: Path) -> None:
    path = tmp_path / "policy.jsonl"
    with PolicySidecar(path, "session") as sidecar:
        sidecar.event("policy_tick", monotonic_ns=200, emitted_action={"steer": 0})
        sidecar.event("takeover", monotonic_ns=300)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["event"] for row in rows] == [
        "policy_session_start",
        "policy_tick",
        "takeover",
        "policy_session_end",
    ]


def test_merge_marks_only_short_post_takeover_window_eligible(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "session.json").write_text(
        json.dumps({"session_id": "s", "monotonic_start_ns": 1000})
    )
    write_jsonl(
        session_dir / "labels.jsonl",
        [
            {"frame_id": 1, "file": "f1.jpg", "frame_receipt_ts_ns": -100, "action": {"s": 0}, "flags": {}},
            {"frame_id": 2, "file": "f2.jpg", "frame_receipt_ts_ns": 1_200, "action": {"s": 1}, "flags": {}},
            {"frame_id": 3, "file": "f3.jpg", "frame_receipt_ts_ns": 2_100_000_100, "action": {"s": 0}, "flags": {}},
        ],
    )
    policy = tmp_path / "policy.jsonl"
    write_jsonl(
        policy,
        [
            {"event": "policy_session_start", "monotonic_ns": 900, "session_id": "s"},
            {"event": "takeover", "monotonic_ns": 1_000},
            {"event": "policy_tick", "monotonic_ns": 1_100, "emitted_action": {"s": 1}},
        ],
    )
    result = merge_session(session_dir, policy, pre_takeover_seconds=1, correction_seconds=2.0)
    assert result["counts"]["bad_attempt"] == 1
    assert result["counts"]["human_correction"] == 1
    assert result["counts"]["recovery_reset"] == 1
    assert result["training_eligible_rows"] == 1
