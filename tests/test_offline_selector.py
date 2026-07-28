from __future__ import annotations

import pytest

from wd2_controller.offline_selector import SelectorConfig, select_route_branch


def test_selector_confirms_left_only_when_route_and_screen_agree() -> None:
    decision = select_route_branch(
        {"seek_left": 0.92, "seek_right": 0.02},
        {"left_branch": 0.88, "right_branch": 0.04},
    )
    assert decision.recommendation == "confirm_left"
    assert decision.accepted is True


def test_selector_abstains_when_screen_does_not_confirm_route() -> None:
    decision = select_route_branch(
        {"seek_left": 0.92},
        {"left_branch": 0.30, "right_branch": 0.05},
    )
    assert decision.recommendation == "abstain"
    assert decision.reason == "left_not_screen_confirmed"


def test_right_is_disabled_by_default_but_configurable() -> None:
    scores = ({"seek_right": 0.95}, {"right_branch": 0.90, "left_branch": 0.02})
    assert select_route_branch(*scores).accepted is False
    assert select_route_branch(*scores, SelectorConfig(allow_right=True)).recommendation == "confirm_right"


def test_selector_abstains_on_left_right_conflict() -> None:
    decision = select_route_branch(
        {"seek_left": 0.9, "seek_right": 0.9},
        {"left_branch": 0.9, "right_branch": 0.9},
        SelectorConfig(allow_right=True),
    )
    assert decision.reason == "left_right_conflict"


def test_invalid_scores_are_rejected() -> None:
    with pytest.raises(ValueError):
        select_route_branch({"seek_left": 1.1}, {})
