#!/usr/bin/env python3
"""Probe F2 ridge features against train-only human route geometry labels.

This is a grouped representation diagnostic, not a controller model. It reads
features extracted from the current minimap only, never action history or
future frames, and leaves one complete route group out in each fold.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np


CORE_LABELS = ("arrived", "left", "right", "straight")
FEATURE_SETS = ("quality", "top1_geometry", "top2_geometry")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def path_vector(path: dict[str, object] | None) -> np.ndarray:
    """Flatten one fixed-shape path; the leading value marks its presence."""
    if path is None:
        # 1 presence + 32 points + 16 cos + 16 sin + 15 turns + 7 scalars.
        return np.zeros(87, dtype=np.float64)
    scalars = np.asarray(
        [
            path["cumulative_signed_turn_radians"],
            path["absolute_turn_radians"],
            path["first_bend_distance_fraction"],
            path["straightness"],
            path["path_length_grid_pixels"],
            path["weak_evidence_fraction"],
            path["longest_weak_gap_fraction"],
        ],
        dtype=np.float64,
    )
    return np.concatenate(
        [
            np.ones(1, dtype=np.float64),
            np.asarray(path["anchor_relative_points"], dtype=np.float64).reshape(-1),
            np.asarray(path["tangent_cos"], dtype=np.float64),
            np.asarray(path["tangent_sin"], dtype=np.float64),
            np.asarray(path["signed_turn_increments"], dtype=np.float64),
            scalars,
        ]
    )


def feature_vector(row: dict, feature_set: str) -> np.ndarray:
    geometry = row["ridge_geometry"]
    paths = geometry["paths"]
    quality = np.asarray(
        [
            float(geometry["candidate_count"]),
            float(paths[0]["path_likelihood"]) if paths else 0.0,
            float(geometry["top1_top2_score_margin"]),
            float(geometry["top1_top2_initial_angle_separation_radians"]),
            float(geometry["branch_score_similarity"]),
        ],
        dtype=np.float64,
    )
    if feature_set == "quality":
        return quality
    if feature_set == "top1_geometry":
        return np.concatenate([quality, path_vector(paths[0] if paths else None)])
    if feature_set == "top2_geometry":
        return np.concatenate(
            [
                quality,
                path_vector(paths[0] if paths else None),
                path_vector(paths[1] if len(paths) > 1 else None),
            ]
        )
    raise ValueError(f"unknown feature set: {feature_set}")


def fit_linear_probe(
    features: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a fixed class-balanced, L2-regularized multinomial probe."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-6)
    normalized = (features - mean) / scale
    counts = np.bincount(labels, minlength=len(CORE_LABELS))
    class_weights = len(labels) / (len(CORE_LABELS) * np.maximum(counts, 1))
    weights = np.zeros((features.shape[1], len(CORE_LABELS)), dtype=np.float64)
    bias = np.zeros(len(CORE_LABELS), dtype=np.float64)
    targets = np.eye(len(CORE_LABELS), dtype=np.float64)[labels]
    for _ in range(2000):
        logits = normalized @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        residual = (probabilities - targets) * class_weights[labels, None]
        weights -= 0.04 * (normalized.T @ residual / len(labels) + 1e-3 * weights)
        bias -= 0.04 * residual.mean(axis=0)
    return weights, bias, mean, scale


def predict_probabilities(
    features: np.ndarray,
    parameters: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    weights, bias, mean, scale = parameters
    logits = (features - mean) / scale @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def per_class_f1(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    scores = {}
    for label, name in enumerate(CORE_LABELS):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        scores[name] = 0.0 if not 2 * tp + fp + fn else float(2 * tp / (2 * tp + fp + fn))
    return scores


def score(truth: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    per_class = per_class_f1(truth, prediction)
    return {
        "examples": int(len(truth)),
        "accuracy": float(np.mean(truth == prediction)),
        "macro_f1": float(np.mean(list(per_class.values()))),
        "per_class_f1": per_class,
        "confusion_rows_true_cols_pred": [
            [
                int(np.sum((truth == actual) & (prediction == predicted)))
                for predicted in range(len(CORE_LABELS))
            ]
            for actual in range(len(CORE_LABELS))
        ],
    }


def selective_metrics(
    truth: np.ndarray, probabilities: np.ndarray, coverages: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)
) -> dict[str, object]:
    prediction = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    order = np.argsort(confidence)[::-1]
    result = {}
    for coverage in coverages:
        count = max(1, int(round(coverage * len(truth))))
        accepted = order[:count]
        directional = accepted[np.isin(prediction[accepted], [1, 2])]
        result[f"{coverage:.1f}"] = {
            "accepted": int(count),
            "error_rate": float(np.mean(prediction[accepted] != truth[accepted])),
            "directional_predictions": int(len(directional)),
            "directional_precision": (
                float(np.mean(prediction[directional] == truth[directional]))
                if len(directional)
                else None
            ),
            "minimum_confidence": float(confidence[accepted[-1]]),
        }
    return result


def grouped_probe(rows: list[dict], feature_set: str) -> dict[str, object]:
    label_index = {name: index for index, name in enumerate(CORE_LABELS)}
    eligible = [row for row in rows if row["human_route_geometry"] in label_index]
    features = np.stack([feature_vector(row, feature_set) for row in eligible])
    labels = np.asarray([label_index[row["human_route_geometry"]] for row in eligible])
    groups = np.asarray([row["route_id"] for row in eligible])
    probabilities = np.zeros((len(eligible), len(CORE_LABELS)), dtype=np.float64)
    by_route = {}
    for route_id in sorted(set(groups)):
        test = groups == route_id
        train = ~test
        parameters = fit_linear_probe(features[train], labels[train])
        probabilities[test] = predict_probabilities(features[test], parameters)
        by_route[route_id] = score(labels[test], probabilities[test].argmax(axis=1))
    prediction = probabilities.argmax(axis=1)
    baseline = np.full_like(labels, CORE_LABELS.index("straight"))
    return {
        "feature_count": int(features.shape[1]),
        "leave_one_route_group_out": score(labels, prediction),
        "always_straight_baseline": score(labels, baseline),
        "by_held_out_route": by_route,
        "risk_coverage": selective_metrics(labels, probabilities),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.features)
    label_counts = collections.Counter(row["human_route_geometry"] for row in rows)
    result = {
        "status": "train_only_human_geometry_representation_diagnostic",
        "input_contract": (
            "Current minimap and train-locked anchor only. Human labels are evaluation targets, never features. "
            "No action history, future frame, A/D onset, or development-validation data is used."
        ),
        "grouping": "leave-one-route_id-out over development-train human annotations",
        "core_probe_labels": list(CORE_LABELS),
        "label_distribution": dict(label_counts),
        "rare_states_not_fitted": {
            label: label_counts[label] for label in ("turnaround", "uncertain")
        },
        "probes": {feature_set: grouped_probe(rows, feature_set) for feature_set in FEATURE_SETS},
        "interpretation_rule": (
            "This probe measures whether ridge geometry resembles human-readable route geometry. It cannot "
            "authorize a route-veto; future onset event metrics remain a separate gate."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
