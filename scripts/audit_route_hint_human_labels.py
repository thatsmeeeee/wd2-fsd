#!/usr/bin/env python3
"""Probe current minimap ridge features against vision-first route-hint labels."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from audit_minimap_ridge_human_geometry import (
    FEATURE_SETS,
    feature_vector,
    fit_linear_probe,
    predict_probabilities,
)
from wd2_controller.data import read_jsonl


CORE_LABELS = ("arrived", "keep_road", "seek_left", "seek_right")
MANEUVER_LABEL_INDICES = (2, 3)


def join_labels(labels_paths: list[Path], features_path: Path) -> list[dict]:
    features = {
        f"{row['session_id']}:{row['frame_id']}": row for row in read_jsonl(features_path)
    }
    joined = []
    seen = set()
    for labels_path in labels_paths:
        for label in read_jsonl(labels_path):
            if label["case_id"] in seen:
                raise ValueError(f"duplicate human label case: {label['case_id']}")
            seen.add(label["case_id"])
            row = dict(features[label["case_id"]])
            row["human_route_hint"] = label["human_route_hint"]
            joined.append(row)
    return joined


def per_class_f1(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    result = {}
    for label, name in enumerate(CORE_LABELS):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        result[name] = 0.0 if not 2 * tp + fp + fn else float(2 * tp / (2 * tp + fp + fn))
    return result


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


def maneuver_selectivity(truth: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    maneuver_scores = probabilities[:, MANEUVER_LABEL_INDICES]
    directions = maneuver_scores.argmax(axis=1) + MANEUVER_LABEL_INDICES[0]
    scores = maneuver_scores.max(axis=1)
    dominant = scores > np.maximum(probabilities[:, 0], probabilities[:, 1])
    true_maneuver = np.isin(truth, MANEUVER_LABEL_INDICES)
    result = {}
    for threshold in (0.5, 0.7, 0.8, 0.9, 0.95):
        accepted = dominant & (scores >= threshold)
        correct = accepted & (directions == truth)
        result[str(threshold)] = {
            "accepted_maneuvers": int(accepted.sum()),
            "coverage": float(accepted.mean()),
            "precision": float(correct.sum() / accepted.sum()) if accepted.any() else None,
            "recall": float(correct.sum() / true_maneuver.sum()) if true_maneuver.any() else 0.0,
            "predicted_left": int(np.sum(accepted & (directions == CORE_LABELS.index("seek_left")))),
            "predicted_right": int(np.sum(accepted & (directions == CORE_LABELS.index("seek_right")))),
            "by_direction": {
                name: {
                    "accepted": int(np.sum(accepted & (directions == label))),
                    "precision": (
                        float(
                            np.mean(
                                truth[accepted & (directions == label)] == label
                            )
                        )
                        if np.any(accepted & (directions == label))
                        else None
                    ),
                    "recall": float(
                        np.sum(accepted & (directions == label) & (truth == label))
                        / np.sum(truth == label)
                    )
                    if np.any(truth == label)
                    else 0.0,
                }
                for label, name in ((2, "seek_left"), (3, "seek_right"))
            },
        }
    return result


def grouped_probe(rows: list[dict], feature_set: str) -> dict[str, object]:
    label_index = {name: index for index, name in enumerate(CORE_LABELS)}
    eligible = [row for row in rows if row["human_route_hint"] in label_index]
    features = np.stack([feature_vector(row, feature_set) for row in eligible])
    labels = np.asarray([label_index[row["human_route_hint"]] for row in eligible])
    groups = np.asarray([row["route_id"] for row in eligible])
    probabilities = np.zeros((len(eligible), len(CORE_LABELS)), dtype=np.float64)
    by_route = {}
    for route_id in sorted(set(groups)):
        test = groups == route_id
        train = ~test
        parameters = fit_linear_probe(features[train], labels[train])
        probabilities[test] = predict_probabilities(features[test], parameters)
        by_route[route_id] = {
            **score(labels[test], probabilities[test].argmax(axis=1)),
            "selective_maneuver_predictions": maneuver_selectivity(
                labels[test], probabilities[test]
            ),
        }
    prediction = probabilities.argmax(axis=1)
    baseline = np.full_like(labels, CORE_LABELS.index("keep_road"))
    return {
        "feature_count": int(features.shape[1]),
        "leave_one_route_group_out": score(labels, prediction),
        "always_keep_road_baseline": score(labels, baseline),
        "by_held_out_route": by_route,
        "selective_maneuver_predictions": maneuver_selectivity(labels, probabilities),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = join_labels(args.labels, args.features)
    distribution = collections.Counter(row["human_route_hint"] for row in rows)
    result = {
        "status": "train_only_route_hint_representation_diagnostic",
        "target_contract": (
            "Sparse high-level navigation hint for a vision-first controller. keep_road includes local "
            "curvature; seek_left/seek_right mean selecting another road branch."
        ),
        "input_contract": "Current minimap and locked anchor only; no actions or future frames.",
        "grouping": "leave-one-route_id-out over development-train human annotations",
        "label_distribution": dict(distribution),
        "label_sources": [str(path) for path in args.labels],
        "core_probe_labels": list(CORE_LABELS),
        "rare_states_not_fitted": {
            label: distribution[label] for label in ("turnaround", "uncertain")
        },
        "probes": {feature_set: grouped_probe(rows, feature_set) for feature_set in FEATURE_SETS},
        "promotion_rule": (
            "A route hint may arm visual branch search only after high-precision maneuver predictions "
            "generalize across route groups. It never directly emits or vetoes steering."
        ),
        "development_validation_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
