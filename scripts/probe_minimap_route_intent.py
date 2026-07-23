#!/usr/bin/env python3
"""Measure whether a current-frame minimap route cue predicts an upcoming turn.

This is a feature-quality probe, not a controller.  The input is a fixed
cyan-route mask from the current minimap only.  The label is the first future
left/right event within a bounded window, used solely after extraction for
offline evaluation.  A small linear probe is fitted on development-train and
scored once on development-validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from wd2_controller.data import action_target, crop_minimap, read_jsonl
from wd2_controller.minimap_route import MINIMAP_BOX, route_colour_mask


GRID_SIZE = 8
CLASS_NAMES = ("left", "none", "right")


def route_features(image_path: str) -> np.ndarray:
    """Extract route-mask geometry; every value is available at this frame."""
    with Image.open(image_path) as image:
        minimap = crop_minimap(image, MINIMAP_BOX)
    mask = route_colour_mask(minimap)
    height, width = mask.shape
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        summary = np.zeros(10, dtype=np.float64)
    else:
        ys = coordinates[:, 0] / max(height - 1, 1)
        xs = coordinates[:, 1] / max(width - 1, 1)
        covariance = np.cov(np.stack([xs, ys]), bias=True) if len(coordinates) > 1 else np.zeros((2, 2))
        summary = np.array(
            [
                mask.mean(),
                xs.mean(),
                ys.mean(),
                xs.std(),
                ys.std(),
                covariance[0, 1],
                np.quantile(xs, 0.10),
                np.quantile(xs, 0.90),
                np.quantile(ys, 0.10),
                np.quantile(ys, 0.90),
            ],
            dtype=np.float64,
        )
    low_resolution = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (GRID_SIZE, GRID_SIZE), Image.Resampling.BOX
    )
    return np.concatenate([summary, np.asarray(low_resolution, dtype=np.float64).reshape(-1) / 255.0])


def next_steer_onset(rows: list[dict], index: int, horizon_ticks: int) -> int | None:
    """Return first future left/right onset, none, or None when data is unusable.

    A row that is already steering is deliberately excluded: the probe asks
    whether a current route state provides advance intent before a manoeuvre.
    """
    if action_target(rows[index], "event")["steer"]:
        return None
    frame_id = rows[index]["frame_id"]
    for offset in range(1, horizon_ticks + 1):
        candidate = index + offset
        if candidate >= len(rows) or rows[candidate]["frame_id"] != frame_id + offset:
            return None
        steer = action_target(rows[candidate], "event")["steer"]
        if steer:
            return steer + 1
    return 1


def examples(manifest: Path, horizon_ticks: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rows = [row for row in read_jsonl(manifest) if row.get("valid", True)]
    by_session: dict[str, list[dict]] = {}
    for row in rows:
        by_session.setdefault(row["session_id"], []).append(row)
    feature_rows: list[np.ndarray] = []
    labels: list[int] = []
    sessions: list[str] = []
    for session_id, session_rows in sorted(by_session.items()):
        session_rows.sort(key=lambda row: row["frame_id"])
        for index, row in enumerate(session_rows):
            label = next_steer_onset(session_rows, index, horizon_ticks)
            if label is None:
                continue
            feature_rows.append(route_features(row["absolute_file"]))
            labels.append(label)
            sessions.append(session_id)
    return np.stack(feature_rows), np.asarray(labels, dtype=np.int64), sessions


def macro_f1(truth: np.ndarray, prediction: np.ndarray) -> float:
    scores = []
    for label in range(3):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        scores.append(0.0 if not 2 * tp + fp + fn else float(2 * tp / (2 * tp + fp + fn)))
    return float(np.mean(scores))


def per_class_f1(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    result = {}
    for label, name in enumerate(CLASS_NAMES):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        result[name] = 0.0 if not 2 * tp + fp + fn else float(2 * tp / (2 * tp + fp + fn))
    return result


def fit_linear_probe(features: np.ndarray, labels: np.ndarray, *, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a fixed, class-balanced multinomial logistic probe with mini-batches."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-6)
    normalized = (features - mean) / scale
    classes, counts = np.unique(labels, return_counts=True)
    class_weight = np.ones(3, dtype=np.float64)
    class_weight[classes] = len(labels) / (len(classes) * counts)
    weights = np.zeros((normalized.shape[1], 3), dtype=np.float64)
    bias = np.zeros(3, dtype=np.float64)
    rng = np.random.default_rng(seed)
    for _ in range(1200):
        indices = rng.integers(0, len(normalized), size=min(512, len(normalized)))
        x, y = normalized[indices], labels[indices]
        logits = x @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(len(y)), y] -= 1.0
        probabilities *= class_weight[y, None]
        weights -= 0.05 * ((x.T @ probabilities) / len(x) + 1e-4 * weights)
        bias -= 0.05 * probabilities.mean(axis=0)
    return weights, bias, mean, scale


def predict(features: np.ndarray, parameters: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    weights, bias, mean, scale = parameters
    return ((features - mean) / scale @ weights + bias).argmax(axis=1)


def score(truth: np.ndarray, prediction: np.ndarray, sessions: list[str]) -> dict[str, object]:
    confusion = [
        [int(np.sum((truth == actual) & (prediction == predicted))) for predicted in range(3)]
        for actual in range(3)
    ]
    by_session = {}
    for session in sorted(set(sessions)):
        mask = np.asarray([value == session for value in sessions])
        by_session[session] = {
            "examples": int(mask.sum()),
            "macro_f1": macro_f1(truth[mask], prediction[mask]),
            "always_none_macro_f1": macro_f1(truth[mask], np.full(int(mask.sum()), 1)),
        }
    return {
        "examples": int(len(truth)),
        "macro_f1": macro_f1(truth, prediction),
        "per_class_f1": per_class_f1(truth, prediction),
        "always_none_macro_f1": macro_f1(truth, np.full_like(truth, 1)),
        "target_distribution": {CLASS_NAMES[label]: int(np.sum(truth == label)) for label in range(3)},
        "predicted_distribution": {CLASS_NAMES[label]: int(np.sum(prediction == label)) for label in range(3)},
        "confusion_rows_true_cols_pred": confusion,
        "by_session": by_session,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon-ticks", type=int, default=9)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if args.horizon_ticks < 1:
        raise SystemExit("--horizon-ticks must be positive")
    train_features, train_labels, _ = examples(args.train_manifest, args.horizon_ticks)
    val_features, val_labels, val_sessions = examples(args.val_manifest, args.horizon_ticks)
    parameters = fit_linear_probe(train_features, train_labels, seed=args.seed)
    result = {
        "status": "diagnostic_only",
        "feature_source": "current minimap cyan-route mask geometry only",
        "evaluation_label": "first future event-target steer onset in the window; never used as input",
        "horizon_ticks": args.horizon_ticks,
        "horizon_seconds_at_7p5hz": args.horizon_ticks / 7.5,
        "train": score(train_labels, predict(train_features, parameters), ["train"] * len(train_labels)),
        "validation": score(val_labels, predict(val_features, parameters), val_sessions),
        "promotion_rule": (
            "A route-state prototype is justified only if validation materially exceeds the always-none "
            "baseline and the gain is not confined to one session. This probe does not authorize controller training."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
