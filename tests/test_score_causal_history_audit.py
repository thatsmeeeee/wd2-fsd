from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "score_causal_history_audit.py"
SPEC = importlib.util.spec_from_file_location("score_causal_history_audit", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_slice_name_separates_onset_continuation_and_release() -> None:
    neutral = {"steer": 0}
    left = {"steer": -1}
    assert MODULE.slice_name(neutral, left) == "steer_onset"
    assert MODULE.slice_name(left, left) == "steer_continuation"
    assert MODULE.slice_name(left, neutral) == "steer_release"
    assert MODULE.slice_name(neutral, neutral) == "straight_continuation"


def test_macro_f1_is_perfect_for_identical_actions() -> None:
    assert MODULE.macro_f1([-1, 0, 1], [-1, 0, 1]) == 1.0
