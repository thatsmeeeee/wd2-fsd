from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_minimap_ridge_human_geometry.py"
SPEC = importlib.util.spec_from_file_location("minimap_ridge_human_geometry", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_linear_probe_fits_separable_classes() -> None:
    features = np.repeat(np.eye(4), 8, axis=0)
    labels = np.repeat(np.arange(4), 8)
    parameters = MODULE.fit_linear_probe(features, labels)
    prediction = MODULE.predict_probabilities(features, parameters).argmax(axis=1)
    np.testing.assert_array_equal(prediction, labels)


def test_missing_path_vector_has_fixed_shape() -> None:
    assert MODULE.path_vector(None).shape == (87,)
