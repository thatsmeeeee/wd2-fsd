from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "probe_minimap_route_intent.py"
SPEC = importlib.util.spec_from_file_location("minimap_route_intent_probe", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(frame_id: int, steer: int) -> dict:
    return {"frame_id": frame_id, "action": {"steer": steer, "throttle": 0, "brake_reverse": 0}}


def test_next_steer_onset_uses_future_only_after_a_neutral_current_tick() -> None:
    rows = [row(10, 0), row(11, 0), row(12, 1)]
    assert MODULE.next_steer_onset(rows, 0, 2) == 2
    assert MODULE.next_steer_onset(rows, 2, 2) is None


def test_next_steer_onset_rejects_missing_frame_gap() -> None:
    rows = [row(10, 0), row(12, -1)]
    assert MODULE.next_steer_onset(rows, 0, 2) is None
