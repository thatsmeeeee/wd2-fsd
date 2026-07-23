from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_minimap_anchor_ridges.py"
SPEC = importlib.util.spec_from_file_location("minimap_anchor_ridges", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_ridge_follows_a_strong_horizontal_soft_route() -> None:
    values = np.zeros((MODULE.GRID_SIZE, MODULE.GRID_SIZE), dtype=np.float64)
    anchor_x = round(MODULE.ANCHOR[0] * (MODULE.GRID_SIZE - 1))
    anchor_y = round(MODULE.ANCHOR[1] * (MODULE.GRID_SIZE - 1))
    for radius in MODULE.RADII.astype(int):
        values[anchor_y, anchor_x + radius] = 1.0
    candidate = MODULE.ridge_candidates(values)[0]
    points = np.asarray(candidate["points"])
    assert candidate["mean_evidence"] > 0.7
    assert points[-1, 0] > points[0, 0]
    assert abs(points[-1, 1] - points[0, 1]) < 3.0
    geometry = MODULE.ridge_geometry([candidate])
    path = geometry["paths"][0]
    assert len(path["anchor_relative_points"]) == MODULE.RESAMPLED_POINT_COUNT
    assert path["straightness"] > 0.99
    assert path["absolute_turn_radians"] < 0.01
    assert path["first_bend_distance_fraction"] == 1.0
    assert path["longest_weak_gap_fraction"] < 0.1


def test_resample_polyline_uses_equal_arc_length_spacing() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0], [4.0, 0.0]])
    sampled = MODULE.resample_polyline(points, count=5)
    np.testing.assert_allclose(sampled[:, 0], [0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(sampled[:, 1], 0.0)


def test_geometry_records_turn_gap_and_branch_ambiguity() -> None:
    angles = np.linspace(0.0, np.pi / 2, len(MODULE.RADII))
    anchor = np.array(
        [
            MODULE.ANCHOR[0] * (MODULE.GRID_SIZE - 1),
            MODULE.ANCHOR[1] * (MODULE.GRID_SIZE - 1),
        ]
    )
    points = np.column_stack(
        (
            anchor[0] + MODULE.RADII * np.cos(angles),
            anchor[1] + MODULE.RADII * np.sin(angles),
        )
    )
    first = {
        "points": points,
        "sample_evidence": np.r_[np.ones(8), np.zeros(5), np.ones(8)],
        "mean_evidence": 0.75,
        "score": 0.50,
        "initial_angle_radians": 0.0,
    }
    second = {
        **first,
        "score": 0.45,
        "initial_angle_radians": np.pi / 2,
    }
    geometry = MODULE.ridge_geometry([first, second])
    path = geometry["paths"][0]
    assert path["absolute_turn_radians"] > 0.5
    assert path["first_bend_distance_fraction"] < 1.0
    assert path["longest_weak_gap_fraction"] == 5 / len(MODULE.RADII)
    assert np.isclose(geometry["top1_top2_score_margin"], 0.05)
    assert np.isclose(geometry["top1_top2_initial_angle_separation_radians"], np.pi / 2)
    assert 0.8 < geometry["branch_score_similarity"] < 1.0
