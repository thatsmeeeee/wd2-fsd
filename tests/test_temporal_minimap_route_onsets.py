from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_temporal_minimap_route_onsets.py"
SPEC = importlib.util.spec_from_file_location("temporal_minimap_route_onsets", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_target_is_strictly_after_decision_and_history_marks_strict_cohort() -> None:
    onsets = [(2_000_000_000, "left"), (4_000_000_000, "right")]
    label, strict, next_onset = MODULE.target_for_frame(1_500_000_000, 10_000_000_000, [], onsets)
    assert MODULE.CLASS_NAMES[label] == "left"
    assert strict
    assert next_onset == 2_000_000_000
    _, strict_after_recent, _ = MODULE.target_for_frame(
        2_500_000_000, 10_000_000_000, [], onsets
    )
    assert not strict_after_recent


def test_linear_probe_fits_simple_three_class_data() -> None:
    features = np.repeat(np.eye(3), 20, axis=0)
    labels = np.repeat(np.arange(3), 20)
    parameters = MODULE.fit_linear_probe(features, labels, seed=1)
    prediction = MODULE.predict_probabilities(features, parameters).argmax(axis=1)
    np.testing.assert_array_equal(prediction, labels)
