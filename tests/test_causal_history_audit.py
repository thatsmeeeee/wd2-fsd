from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_v3_history_counterfactual.py"
SPEC = importlib.util.spec_from_file_location("causal_history_audit", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_counterfactual_history_transforms_preserve_action_shape() -> None:
    history = [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]
    assert MODULE.transform_history(history, "neutral") == [[0.0] * 4, [0.0] * 4]
    assert MODULE.transform_history(history, "repeat_last_expert") == [history[-1], history[-1]]
    assert MODULE.transform_history(history, "opposite_steer") == [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]]
    assert MODULE.transform_history(history, "pedal_swap") == [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]]


def test_js_divergence_is_symmetric_and_zero_for_identical_distributions() -> None:
    first = [0.8, 0.1, 0.1]
    second = [0.1, 0.8, 0.1]
    assert MODULE.js_divergence(first, first) == 0.0
    assert MODULE.js_divergence(first, second) == MODULE.js_divergence(second, first)
