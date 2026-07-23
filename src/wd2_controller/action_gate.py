"""Deterministic safety gate between model output and a future key executor."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


@dataclass(frozen=True)
class KeyboardAction:
    steer: int = 0  # -1, 0, +1
    throttle: bool = False
    brake_reverse: bool = False
    handbrake: bool = False

    def normalized(self) -> "KeyboardAction":
        steer = -1 if self.steer < 0 else 1 if self.steer > 0 else 0
        # Brake has priority: W+S is never a legal keyboard state.
        throttle = bool(self.throttle) and not bool(self.brake_reverse)
        return KeyboardAction(steer, throttle, bool(self.brake_reverse), bool(self.handbrake))


@dataclass(frozen=True)
class GateDecision:
    action: KeyboardAction
    allowed: bool
    reason: str


@dataclass(frozen=True)
class ActionConfidence:
    """Confidence in every discrete decision that forms a keyboard action."""

    steering: float
    throttle: float
    brake_reverse: float

    @property
    def minimum(self) -> float:
        """Conservative confidence for gating the complete proposed action."""
        return min(self.steering, self.throttle, self.brake_reverse)


def action_confidence(
    steering_probabilities: Sequence[float],
    pedal_probabilities: Sequence[float],
) -> ActionConfidence:
    """Convert model class probabilities to selected-decision confidence.

    Steering is a three-class softmax, so the chosen-class confidence is its
    maximum probability. Each pedal is an independent binary sigmoid output;
    confidence must therefore describe the selected state, including a
    confident key-up decision (``1 - p`` when the probability is below 0.5).
    """
    if len(steering_probabilities) != 3:
        raise ValueError("steering_probabilities must contain three classes")
    if len(pedal_probabilities) != 2:
        raise ValueError("pedal_probabilities must contain throttle and brake")
    probabilities = [float(value) for value in (*steering_probabilities, *pedal_probabilities)]
    if any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError("model probabilities must be finite values in [0, 1]")
    throttle, brake_reverse = probabilities[3:]
    return ActionConfidence(
        steering=max(probabilities[:3]),
        throttle=max(throttle, 1.0 - throttle),
        brake_reverse=max(brake_reverse, 1.0 - brake_reverse),
    )


class ActionGate:
    """Fail-closed guard used by shadow mode and eventual live control.

    The gate deliberately does not know how to post CGEvents. It only returns a
    legal desired state, which keeps the model and the future executor separate.
    """

    def __init__(self, min_confidence: float = 0.65, max_steer_hold_ticks: int = 30) -> None:
        self.min_confidence = min_confidence
        self.max_steer_hold_ticks = max_steer_hold_ticks
        self._last = KeyboardAction()
        self._steer_hold_ticks = 0

    def reset(self) -> GateDecision:
        self._last = KeyboardAction()
        self._steer_hold_ticks = 0
        return GateDecision(self._last, False, "reset")

    def decide(
        self,
        proposed: KeyboardAction,
        *,
        frame_valid: bool,
        focused: bool,
        confidence: float,
        manual_takeover: bool = False,
    ) -> GateDecision:
        if manual_takeover:
            return self.reset_with_reason("manual_takeover")
        if not frame_valid:
            return self.reset_with_reason("invalid_frame")
        if not focused:
            return self.reset_with_reason("focus_lost")
        if confidence < self.min_confidence:
            return self.reset_with_reason("low_confidence")

        action = proposed.normalized()
        if action.steer != 0 and action.steer == self._last.steer:
            self._steer_hold_ticks += 1
        else:
            self._steer_hold_ticks = 1 if action.steer else 0
        if self._steer_hold_ticks > self.max_steer_hold_ticks:
            action = KeyboardAction(0, action.throttle, action.brake_reverse, action.handbrake)
            self._steer_hold_ticks = 0
            self._last = action
            return GateDecision(action, True, "steer_hold_limited")

        self._last = action
        return GateDecision(action, True, "allowed")

    def reset_with_reason(self, reason: str) -> GateDecision:
        self._last = KeyboardAction()
        self._steer_hold_ticks = 0
        return GateDecision(self._last, False, reason)
