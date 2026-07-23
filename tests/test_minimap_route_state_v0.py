from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_minimap_route_state_v0.py"
SPEC = importlib.util.spec_from_file_location("minimap_route_state_v0", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(frame_id: int, steer: int) -> dict:
    return {"frame_id": frame_id, "action": {"steer": steer, "throttle": 0, "brake_reverse": 0}}


def test_future_label_is_not_available_when_current_tick_already_steers() -> None:
    rows = [row(4, 0), row(5, -1), row(6, 0)]
    assert MODULE.future_label(rows, 0, 2) == "left"
    assert MODULE.future_label(rows, 1, 2) is None


def test_future_label_rejects_noncontiguous_future_frames() -> None:
    assert MODULE.future_label([row(4, 0), row(6, 1)], 0, 2) is None


def test_endpoint_nearest_center_selects_the_closer_route_extreme() -> None:
    coordinates = np.array([[0.0, 10.0], [50.0, 10.0], [100.0, 10.0]])
    source, distance = MODULE.endpoint_nearest_center(coordinates, np.array([75.0, 10.0]))
    assert source.tolist() == [100.0, 10.0]
    assert distance == 25.0
