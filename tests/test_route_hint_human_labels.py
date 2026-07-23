from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_route_hint_human_labels.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("route_hint_human_labels", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_selective_maneuver_precision_counts_only_matching_directions() -> None:
    truth = np.asarray([2, 3, 1, 2])
    probabilities = np.asarray(
        [
            [0.0, 0.1, 0.9, 0.0],
            [0.0, 0.1, 0.0, 0.9],
            [0.0, 0.1, 0.8, 0.1],
            [0.0, 0.1, 0.1, 0.8],
        ]
    )
    result = MODULE.maneuver_selectivity(truth, probabilities)["0.8"]
    assert result["accepted_maneuvers"] == 4
    assert result["precision"] == 0.5
    assert result["recall"] == 2 / 3
