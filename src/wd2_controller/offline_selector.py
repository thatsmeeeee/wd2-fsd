"""Offline route/screen confirmation selector.

This component emits a high-level recommendation or abstention only.  It has
no keyboard, executor, policy, or live-control dependency by design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class SelectorConfig:
    route_threshold: float = 0.70
    branch_threshold: float = 0.70
    branch_margin: float = 0.10
    allow_right: bool = False

    def __post_init__(self) -> None:
        for name in ("route_threshold", "branch_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.branch_margin < 0.0 or self.branch_margin > 1.0:
            raise ValueError("branch_margin must be in [0, 1]")


@dataclass(frozen=True)
class SelectorDecision:
    recommendation: str
    accepted: bool
    confidence: float
    reason: str


def _score(scores: Mapping[str, float], key: str) -> float:
    value = float(scores.get(key, 0.0))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"score for {key!r} must be in [0, 1]")
    return value


def select_route_branch(
    route_scores: Mapping[str, float],
    branch_scores: Mapping[str, float],
    config: SelectorConfig | None = None,
) -> SelectorDecision:
    """Confirm a route hint only when the current screen independently agrees.

    ``route_scores`` and ``branch_scores`` are probabilities from calibrated
    offline models.  The result is deliberately a semantic recommendation,
    never a low-level steering command.
    """
    config = config or SelectorConfig()
    route_left = _score(route_scores, "seek_left")
    route_right = _score(route_scores, "seek_right")
    branch_left = _score(branch_scores, "left_branch")
    branch_right = _score(branch_scores, "right_branch")

    left_ok = (
        route_left >= config.route_threshold
        and branch_left >= config.branch_threshold
        and branch_left - branch_right >= config.branch_margin
    )
    right_ok = (
        config.allow_right
        and route_right >= config.route_threshold
        and branch_right >= config.branch_threshold
        and branch_right - branch_left >= config.branch_margin
    )
    if (
        config.allow_right
        and route_left >= config.route_threshold
        and route_right >= config.route_threshold
        and branch_left >= config.branch_threshold
        and branch_right >= config.branch_threshold
        and abs(branch_left - branch_right) < config.branch_margin
    ):
        return SelectorDecision("abstain", False, 0.0, "left_right_conflict")
    if left_ok and right_ok:
        return SelectorDecision("abstain", False, 0.0, "left_right_conflict")
    if left_ok:
        return SelectorDecision(
            "confirm_left", True, min(route_left, branch_left), "route_and_screen_agree_left"
        )
    if right_ok:
        return SelectorDecision(
            "confirm_right", True, min(route_right, branch_right), "route_and_screen_agree_right"
        )
    if route_left >= config.route_threshold and branch_left < config.branch_threshold:
        return SelectorDecision("abstain", False, min(route_left, branch_left), "left_not_screen_confirmed")
    if route_right >= config.route_threshold and branch_right < config.branch_threshold:
        return SelectorDecision("abstain", False, min(route_right, branch_right), "right_not_screen_confirmed")
    if branch_left >= config.branch_threshold or branch_right >= config.branch_threshold:
        return SelectorDecision("abstain", False, 0.0, "screen_without_route_confirmation")
    return SelectorDecision("abstain", False, 0.0, "below_threshold")
