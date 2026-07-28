"""Shared sidecar and offline merge contract for human-gated interventions.

The bridge is observational: it never emits keys.  Python writes policy
proposals and takeover events; the passive Swift recorder keeps physical
keyboard/frame records.  The merger aligns the two streams by monotonic time
and marks only the short post-takeover window as ``human_correction``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable


BRIDGE_SCHEMA_VERSION = 1


class PolicySidecar:
    """Line-buffered JSONL writer; safe to omit when no log path is provided."""

    def __init__(self, path: Path | None, session_id: str) -> None:
        self.path = path
        self.session_id = session_id
        self.handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = path.open("a", encoding="utf-8", buffering=1)
            self.event(
                "policy_session_start",
                monotonic_ns=time.monotonic_ns(),
                session_id=session_id,
                clock_source="python_time.monotonic_ns",
            )

    def event(self, event: str, *, monotonic_ns: int | None = None, **payload: object) -> None:
        if self.handle is None:
            return
        row = {
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "event": event,
            "session_id": self.session_id,
            "monotonic_ns": monotonic_ns if monotonic_ns is not None else time.monotonic_ns(),
            **payload,
        }
        self.handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.handle.flush()

    def close(self) -> None:
        if self.handle is not None:
            self.event("policy_session_end")
            self.handle.close()
            self.handle = None

    def __enter__(self) -> "PolicySidecar":
        return self

    def __exit__(self, *_unused: object) -> None:
        self.close()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _nearest(rows: list[dict], timestamp_ns: int, key: str) -> tuple[dict | None, int | None]:
    if not rows:
        return None, None
    row = min(rows, key=lambda item: abs(int(item[key]) - timestamp_ns))
    return row, abs(int(row[key]) - timestamp_ns)


def merge_session(
    session_dir: Path,
    policy_log: Path,
    *,
    pre_takeover_seconds: float = 8.0,
    correction_seconds: float = 2.0,
    max_alignment_ms: float = 250.0,
) -> dict:
    """Merge a passive recorder session with a Python policy sidecar.

    Output rows reference the recorder's existing frame files.  A row is
    training-eligible only when it is a physical-human action in the short
    ``human_correction`` window after takeover and passes recorder validity.
    Recovery after that window is retained for audit but is not relabelled as a
    clean replay.
    """
    session = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    recorder_rows = read_jsonl(session_dir / "labels.jsonl")
    policy_rows = read_jsonl(policy_log)
    starts = [row for row in policy_rows if row.get("event") == "policy_session_start"]
    policy_start = int(starts[0]["monotonic_ns"]) if starts else None
    recorder_start = int(session.get("monotonic_start_ns", 0)) or None
    offset_ns = recorder_start - policy_start if recorder_start and policy_start else 0
    normalized = []
    for row in policy_rows:
        if row.get("event") == "policy_tick":
            normalized.append({**row, "aligned_monotonic_ns": int(row["monotonic_ns"]) + offset_ns})
    normalized.sort(key=lambda row: int(row["aligned_monotonic_ns"]))
    takeover_rows = [row for row in policy_rows if row.get("event") == "takeover"]
    takeover_ns = None
    if takeover_rows:
        takeover_ns = int(takeover_rows[0]["monotonic_ns"]) + offset_ns
    max_alignment_ns = int(max_alignment_ms * 1_000_000)
    output_rows = []
    for recorder in recorder_rows:
        timestamp_ns = int(recorder["frame_receipt_ts_ns"])
        policy, alignment_ns = _nearest(normalized, timestamp_ns, "aligned_monotonic_ns")
        if alignment_ns is None or alignment_ns > max_alignment_ns:
            policy, alignment_ns = None, None
        section = "unmatched"
        if takeover_ns is not None:
            delta_ns = timestamp_ns - takeover_ns
            if -int(pre_takeover_seconds * 1e9) <= delta_ns < 0:
                section = "bad_attempt"
            elif 0 <= delta_ns <= int(correction_seconds * 1e9):
                section = "human_correction"
            elif delta_ns > int(correction_seconds * 1e9):
                section = "recovery_reset"
        row = {
            "bridge_schema_version": BRIDGE_SCHEMA_VERSION,
            "session_id": session.get("session_id"),
            "scenario_id": f"intervention_{session.get('session_id')}",
            "section": section,
            "frame_id": recorder.get("frame_id"),
            "frame_receipt_ts_ns": timestamp_ns,
            "absolute_file": str((session_dir / recorder["file"]).resolve()),
            "action": recorder.get("action"),
            "action_source": "physical_human" if section == "human_correction" else "none",
            "focus_valid": recorder.get("flags", {}).get("focus_valid", True),
            "window_valid": recorder.get("flags", {}).get("window_valid", True),
            "takeover_monotonic_ns": takeover_ns,
            "alignment_delta_ms": alignment_ns / 1_000_000 if alignment_ns is not None else None,
            "model_action": policy.get("emitted_action") if policy else None,
            "model_proposal": policy.get("proposal") if policy else None,
            "model_confidence": policy.get("confidence") if policy else None,
            "training_eligible": bool(
                section == "human_correction"
                and recorder.get("flags", {}).get("focus_valid", True)
                and recorder.get("flags", {}).get("window_valid", True)
            ),
        }
        output_rows.append(row)
    return {
        "bridge_schema_version": BRIDGE_SCHEMA_VERSION,
        "session_id": session.get("session_id"),
        "scenario_id": f"intervention_{session.get('session_id')}",
        "clock_alignment_offset_ns": offset_ns,
        "takeover_monotonic_ns": takeover_ns,
        "pre_takeover_seconds": pre_takeover_seconds,
        "correction_seconds": correction_seconds,
        "max_alignment_ms": max_alignment_ms,
        "rows": output_rows,
        "counts": {
            section: sum(row["section"] == section for row in output_rows)
            for section in ("bad_attempt", "human_correction", "recovery_reset", "unmatched")
        },
        "training_eligible_rows": sum(row["training_eligible"] for row in output_rows),
        "scope": "offline audit/correction dataset; no automatic resume or live authorization",
    }


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count
