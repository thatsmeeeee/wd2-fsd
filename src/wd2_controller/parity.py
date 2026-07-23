"""Shared label contract for deployment-parity evaluators."""

from __future__ import annotations

from typing import Any

from .data import action_target


def parity_target(row: dict[str, Any], target_mode: str) -> dict[str, int]:
    """Return the configured label, including event pulses when requested."""
    return action_target(row, target_mode)


def parity_action_vector(row: dict[str, Any], target_mode: str) -> list[float]:
    target = parity_target(row, target_mode)
    return [
        float(target["throttle"]),
        float(target["steer"] < 0),
        float(target["steer"] > 0),
        float(target["brake_reverse"]),
    ]
