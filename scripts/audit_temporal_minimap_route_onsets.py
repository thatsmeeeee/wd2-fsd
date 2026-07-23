#!/usr/bin/env python3
"""Train-only grouped audit of causal F2 ridge history against future A/D onsets.

Action events are read only after all minimap features have been materialised.
They define cohorts and offline future targets; they are never model inputs.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from wd2_controller.causal_features import DEFAULT_WINDOWS_SECONDS, causal_temporal_features
from wd2_controller.data import read_jsonl


CLASS_NAMES = ("left", "none", "right")
MAXIMUM_HORIZON_SECONDS = 6.0
STRICT_HISTORY_SECONDS = 1.0
POINT_INDICES = (0, 3, 7, 11, 15)
TURN_INDICES = (0, 3, 7, 11, 14)
SCALAR_FEATURE_COUNT = 12


def steer_onsets(session_dir: Path) -> list[tuple[int, str]]:
    result = []
    for event in read_jsonl(session_dir / "key_events.jsonl"):
        if (
            event.get("event") == "down"
            and not event.get("repeat", False)
            and event.get("key") in {"A", "D"}
        ):
            result.append(
                (int(event["receipt_ts_ns"]), "left" if event["key"] == "A" else "right")
            )
    return sorted(result)


def steering_active_at(events: list[dict], timestamp_ns: int) -> bool:
    state = {"a": False, "d": False}
    for event in events:
        if int(event["receipt_ts_ns"]) > timestamp_ns:
            break
        state.update({key: bool(value) for key, value in event.get("state", {}).items() if key in state})
    return state["a"] or state["d"]


def current_ridge_vector(row: dict) -> np.ndarray:
    """Compact current-only top-1 ridge representation with no label-derived values."""
    geometry = row["ridge_geometry"]
    paths = geometry["paths"]
    if not paths:
        path = {
            "anchor_relative_points": np.zeros((16, 2)),
            "tangent_cos": np.zeros(16),
            "tangent_sin": np.zeros(16),
            "signed_turn_increments": np.zeros(15),
            "cumulative_signed_turn_radians": 0.0,
            "absolute_turn_radians": 0.0,
            "first_bend_distance_fraction": 1.0,
            "straightness": 0.0,
            "path_length_grid_pixels": 0.0,
            "path_likelihood": 0.0,
            "weak_evidence_fraction": 1.0,
            "longest_weak_gap_fraction": 1.0,
        }
    else:
        path = paths[0]
    points = np.asarray(path["anchor_relative_points"], dtype=np.float64)[list(POINT_INDICES)]
    tangent_cos = np.asarray(path["tangent_cos"], dtype=np.float64)[list(POINT_INDICES)]
    tangent_sin = np.asarray(path["tangent_sin"], dtype=np.float64)[list(POINT_INDICES)]
    turns = np.asarray(path["signed_turn_increments"], dtype=np.float64)[list(TURN_INDICES)]
    quality = np.asarray(
        [
            float(geometry["candidate_count"]),
            float(geometry["top1_top2_score_margin"]),
            float(geometry["top1_top2_initial_angle_separation_radians"]),
            float(geometry["branch_score_similarity"]),
            float(path["path_likelihood"]),
            float(path["cumulative_signed_turn_radians"]),
            float(path["absolute_turn_radians"]),
            float(path["first_bend_distance_fraction"]),
            float(path["straightness"]),
            float(path["path_length_grid_pixels"]),
            float(path["weak_evidence_fraction"]),
            float(path["longest_weak_gap_fraction"]),
        ]
    )
    return np.concatenate([quality, points.reshape(-1), tangent_cos, tangent_sin, turns])


def target_for_frame(
    timestamp_ns: int,
    end_timestamp_ns: int,
    events: list[dict],
    onsets: list[tuple[int, str]],
) -> tuple[int | None, bool, int | None]:
    """Return operational target, strict membership, and next-onset timestamp."""
    horizon_ns = int(MAXIMUM_HORIZON_SECONDS * 1e9)
    if timestamp_ns + horizon_ns > end_timestamp_ns:
        return None, False, None
    if steering_active_at(events, timestamp_ns):
        return None, False, None
    future = [(time, direction) for time, direction in onsets if time > timestamp_ns]
    next_timestamp = future[0][0] if future else None
    if next_timestamp is None or next_timestamp > timestamp_ns + horizon_ns:
        label = CLASS_NAMES.index("none")
        next_timestamp = None
    else:
        tied = {direction for time, direction in future if time == next_timestamp}
        if len(tied) != 1:
            return None, False, None
        label = CLASS_NAMES.index(next(iter(tied)))
    strict_start = timestamp_ns - int(STRICT_HISTORY_SECONDS * 1e9)
    strict = not any(strict_start < time <= timestamp_ns for time, _ in onsets)
    return label, strict, next_timestamp


def fit_linear_probe(
    features: np.ndarray, labels: np.ndarray, *, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-6)
    normalized = (features - mean) / scale
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    class_weights = len(labels) / (len(CLASS_NAMES) * np.maximum(counts, 1))
    weights = np.zeros((features.shape[1], len(CLASS_NAMES)), dtype=np.float64)
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for _ in range(1200):
        indices = rng.integers(0, len(features), size=min(512, len(features)))
        x, y = normalized[indices], labels[indices]
        logits = x @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        probabilities[np.arange(len(y)), y] -= 1.0
        probabilities *= class_weights[y, None]
        weights -= 0.035 * (x.T @ probabilities / len(x) + 2e-3 * weights)
        bias -= 0.035 * probabilities.mean(axis=0)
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
    result = {}
    for label, name in enumerate(CLASS_NAMES):
        tp = np.sum((truth == label) & (prediction == label))
        fp = np.sum((truth != label) & (prediction == label))
        fn = np.sum((truth == label) & (prediction != label))
        result[name] = 0.0 if not 2 * tp + fp + fn else float(2 * tp / (2 * tp + fp + fn))
    return result


def frame_score(truth: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    prediction = probabilities.argmax(axis=1)
    per_class = per_class_f1(truth, prediction)
    return {
        "frames": int(len(truth)),
        "accuracy": float(np.mean(truth == prediction)),
        "macro_f1": float(np.mean(list(per_class.values()))),
        "per_class_f1": per_class,
        "confusion_rows_true_cols_pred": [
            [
                int(np.sum((truth == actual) & (prediction == predicted)))
                for predicted in range(len(CLASS_NAMES))
            ]
            for actual in range(len(CLASS_NAMES))
        ],
    }


def prediction_events(
    records: list[dict], probabilities: np.ndarray, mask: np.ndarray, threshold: float
) -> tuple[list[dict], int]:
    events = []
    accepted_frames = 0
    for session_id in sorted({record["session_id"] for record in records}):
        indices = [
            index
            for index, record in enumerate(records)
            if mask[index] and record["session_id"] == session_id
        ]
        active = None
        for index in indices:
            direction_index = 0 if probabilities[index, 0] >= probabilities[index, 2] else 2
            accepted = (
                probabilities[index, direction_index] >= threshold
                and probabilities[index, direction_index] > probabilities[index, 1]
            )
            if not accepted:
                active = None
                continue
            accepted_frames += 1
            record = records[index]
            timestamp = int(record["timestamp_ns"])
            direction = CLASS_NAMES[direction_index]
            if (
                active is not None
                and active["direction"] == direction
                and timestamp - active["end_timestamp_ns"] <= 350_000_000
            ):
                active["end_timestamp_ns"] = timestamp
                active["frames"] += 1
            else:
                active = {
                    "session_id": session_id,
                    "route_id": record["route_id"],
                    "direction": direction,
                    "start_timestamp_ns": timestamp,
                    "end_timestamp_ns": timestamp,
                    "frames": 1,
                }
                events.append(active)
    return events, accepted_frames


def event_score(
    records: list[dict],
    probabilities: np.ndarray,
    mask: np.ndarray,
    onsets_by_session: dict[str, list[tuple[int, str]]],
    threshold: float,
    *,
    route_id: str | None = None,
) -> dict[str, object]:
    scoped_mask = mask.copy()
    if route_id is not None:
        scoped_mask &= np.asarray([record["route_id"] == route_id for record in records])
    events, accepted_frames = prediction_events(records, probabilities, scoped_mask, threshold)
    sessions = sorted({record["session_id"] for index, record in enumerate(records) if scoped_mask[index]})
    session_bounds = {
        session: (
            min(record["timestamp_ns"] for record in records if record["session_id"] == session),
            max(record["timestamp_ns"] for record in records if record["session_id"] == session),
        )
        for session in sessions
    }
    eligible_timestamps = {
        session: [
            int(record["timestamp_ns"])
            for index, record in enumerate(records)
            if scoped_mask[index] and record["session_id"] == session
        ]
        for session in sessions
    }
    targets = []
    candidate_target_count = 0
    for session in sessions:
        start, end = session_bounds[session]
        for timestamp, direction in onsets_by_session[session]:
            if start + int(MAXIMUM_HORIZON_SECONDS * 1e9) <= timestamp <= end:
                candidate_target_count += 1
                if not any(
                    0 < timestamp - decision_timestamp <= 6_000_000_000
                    for decision_timestamp in eligible_timestamps[session]
                ):
                    continue
                targets.append(
                    {"session_id": session, "timestamp_ns": timestamp, "direction": direction}
                )
    matched_events: set[int] = set()
    lead_times = []
    recalled_by_direction = collections.Counter()
    total_by_direction = collections.Counter(target["direction"] for target in targets)
    for target in targets:
        candidates = [
            index
            for index, event in enumerate(events)
            if index not in matched_events
            and event["session_id"] == target["session_id"]
            and event["direction"] == target["direction"]
            and 0 < target["timestamp_ns"] - event["start_timestamp_ns"] <= 6_000_000_000
            and event["end_timestamp_ns"] < target["timestamp_ns"]
        ]
        if not candidates:
            continue
        selected = max(candidates, key=lambda index: events[index]["start_timestamp_ns"])
        matched_events.add(selected)
        recalled_by_direction[target["direction"]] += 1
        lead_times.append(
            (target["timestamp_ns"] - events[selected]["start_timestamp_ns"]) / 1e9
        )
    false_events = [event for index, event in enumerate(events) if index not in matched_events]
    frame_seconds = 1.0 / 7.5
    false_seconds = sum(
        (event["end_timestamp_ns"] - event["start_timestamp_ns"]) / 1e9 + frame_seconds
        for event in false_events
    )
    duration_seconds = sum((end - start) / 1e9 for start, end in session_bounds.values())
    minutes = duration_seconds / 60.0
    opposite = 0
    for event in false_events:
        future = [
            (timestamp, direction)
            for timestamp, direction in onsets_by_session[event["session_id"]]
            if 0 < timestamp - event["start_timestamp_ns"] <= 6_000_000_000
        ]
        if future and future[0][1] != event["direction"]:
            opposite += 1
    recalled = len(matched_events)
    return {
        "threshold": threshold,
        "target_onsets": len(targets),
        "candidate_target_onsets": candidate_target_count,
        "excluded_target_onsets_without_eligible_history": candidate_target_count - len(targets),
        "event_recall": recalled / len(targets) if targets else 0.0,
        "event_recall_by_direction": {
            direction: recalled_by_direction[direction] / total_by_direction[direction]
            if total_by_direction[direction]
            else 0.0
            for direction in ("left", "right")
        },
        "median_lead_time_seconds": float(np.median(lead_times)) if lead_times else None,
        "prediction_events": len(events),
        "false_intent_events": len(false_events),
        "false_intent_events_per_minute": len(false_events) / minutes if minutes else 0.0,
        "false_intent_seconds_per_minute": false_seconds / minutes if minutes else 0.0,
        "opposite_intent_events": opposite,
        "accepted_frame_coverage": accepted_frames / int(scoped_mask.sum()) if scoped_mask.sum() else 0.0,
    }


def budget_points(
    records: list[dict],
    probabilities: np.ndarray,
    mask: np.ndarray,
    onsets_by_session: dict[str, list[tuple[int, str]]],
) -> dict[str, object]:
    directional_scores = np.maximum(probabilities[mask, 0], probabilities[mask, 2])
    directional_dominates = directional_scores > probabilities[mask, 1]
    candidates = np.unique(directional_scores[directional_dominates])
    if len(candidates) > 300:
        indices = np.linspace(0, len(candidates) - 1, 300).astype(int)
        candidates = candidates[indices]
    above_maximum = np.nextafter(float(directional_scores.max()), np.inf)
    thresholds = np.r_[candidates, above_maximum]
    sweep = [event_score(records, probabilities, mask, onsets_by_session, float(value)) for value in thresholds]
    result = {}
    for budget in (0.1, 0.25, 0.5):
        eligible = [row for row in sweep if row["false_intent_events_per_minute"] <= budget]
        selected = max(
            eligible,
            key=lambda row: (
                row["event_recall"],
                -row["false_intent_events_per_minute"],
                row["threshold"],
            ),
        )
        result[str(budget)] = {
            **selected,
            "by_route": {
                route: event_score(
                    records,
                    probabilities,
                    mask,
                    onsets_by_session,
                    float(selected["threshold"]),
                    route_id=route,
                )
                for route in sorted({record["route_id"] for record in records})
            },
        }
    nonzero = [row for row in sweep if row["prediction_events"]]
    result["score_diagnostics"] = {
        "directional_score_quantiles": {
            str(quantile): float(np.quantile(directional_scores, quantile))
            for quantile in (0.5, 0.9, 0.95, 0.99, 0.999)
        },
        "minimum_nonzero_false_intent_events_per_minute": (
            min(row["false_intent_events_per_minute"] for row in nonzero)
            if nonzero
            else None
        ),
        "maximum_event_recall_in_sweep": max(row["event_recall"] for row in sweep),
        "thresholds_evaluated": len(sweep),
    }
    return result


def build_examples(feature_rows: list[dict]) -> tuple[list[dict], dict[str, list[tuple[int, str]]]]:
    by_session: dict[str, list[dict]] = collections.defaultdict(list)
    for row in feature_rows:
        by_session[row["session_id"]].append(row)
    records = []
    onsets_by_session = {}
    leakage_checks = 0
    for session_id, rows in sorted(by_session.items()):
        rows.sort(key=lambda row: int(row["observation_timestamp_ns"]))
        timestamps = np.asarray([int(row["observation_timestamp_ns"]) for row in rows])
        current = np.stack([current_ridge_vector(row) for row in rows])
        temporal, max_input_timestamps = causal_temporal_features(timestamps, current)
        current_width = current.shape[1]
        temporal_scalar_indices = np.concatenate(
            [
                np.arange(block * current_width, block * current_width + SCALAR_FEATURE_COUNT)
                for block in range(1 + 4 * len(DEFAULT_WINDOWS_SECONDS))
            ]
        )
        session_dir = Path(rows[0]["session_dir"])
        events = read_jsonl(session_dir / "key_events.jsonl")
        events.sort(key=lambda event: int(event["receipt_ts_ns"]))
        onsets = steer_onsets(session_dir)
        onsets_by_session[session_id] = onsets
        for index, row in enumerate(rows):
            timestamp = int(timestamps[index])
            label, strict, next_onset = target_for_frame(
                timestamp, int(timestamps[-1]), events, onsets
            )
            if label is not None and next_onset is not None:
                assert int(max_input_timestamps[index]) <= timestamp < next_onset
                leakage_checks += 1
            records.append(
                {
                    "session_id": session_id,
                    "route_id": row["route_id"],
                    "timestamp_ns": timestamp,
                    "current": current[index],
                    "current_scalars": current[index, :SCALAR_FEATURE_COUNT],
                    "temporal": temporal[index],
                    "temporal_scalars": temporal[index, temporal_scalar_indices],
                    "max_input_timestamp_ns": int(max_input_timestamps[index]),
                    "label": label,
                    "strict": strict,
                }
            )
    if not records:
        raise ValueError("no feature rows")
    for record in records:
        assert record["max_input_timestamp_ns"] <= record["timestamp_ns"]
    print(f"leakage assertions checked: {leakage_checks}", flush=True)
    return records, onsets_by_session


def grouped_predictions(
    records: list[dict], feature_name: str, *, seed: int
) -> np.ndarray:
    features = np.stack([record[feature_name] for record in records])
    labels = np.asarray([record["label"] if record["label"] is not None else -1 for record in records])
    groups = np.asarray([record["route_id"] for record in records])
    strict = np.asarray([record["strict"] and record["label"] is not None for record in records])
    probabilities = np.full((len(records), len(CLASS_NAMES)), np.nan)
    for fold, route_id in enumerate(sorted(set(groups))):
        train = strict & (groups != route_id)
        test = (labels >= 0) & (groups == route_id)
        parameters = fit_linear_probe(features[train], labels[train], seed=seed + fold)
        probabilities[test] = predict_probabilities(features[test], parameters)
    return probabilities


def audit_feature_set(
    records: list[dict],
    onsets_by_session: dict[str, list[tuple[int, str]]],
    feature_name: str,
    *,
    seed: int,
) -> dict[str, object]:
    probabilities = grouped_predictions(records, feature_name, seed=seed)
    labels = np.asarray([record["label"] if record["label"] is not None else -1 for record in records])
    operational = labels >= 0
    strict = np.asarray([record["strict"] for record in records]) & operational
    groups = np.asarray([record["route_id"] for record in records])
    return {
        "feature_count": int(len(records[0][feature_name])),
        "strict_pre_onset_frames": frame_score(labels[strict], probabilities[strict]),
        "operational_frames": frame_score(labels[operational], probabilities[operational]),
        "strict_by_route": {
            route: frame_score(
                labels[strict & (groups == route)], probabilities[strict & (groups == route)]
            )
            for route in sorted(set(groups))
        },
        "strict_event_metrics_at_false_alarm_budgets": budget_points(
            records, probabilities, strict, onsets_by_session
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()
    records, onsets_by_session = build_examples(read_jsonl(args.features))
    strict = [record for record in records if record["strict"] and record["label"] is not None]
    operational = [record for record in records if record["label"] is not None]
    result = {
        "status": "train_only_grouped_temporal_onset_diagnostic",
        "input_contract": (
            "Current F2/E1 minimap ridge features plus strictly left-looking history only. A/D events are "
            "used after feature extraction solely for cohorts and future evaluation targets."
        ),
        "causal_windows_seconds": list(DEFAULT_WINDOWS_SECONDS),
        "temporal_aggregates": ["current", "EMA", "slope", "min", "max"],
        "grouping": "leave-one-route_id-out over development-train",
        "label_horizon_seconds": MAXIMUM_HORIZON_SECONDS,
        "strict_history_seconds": STRICT_HISTORY_SECONDS,
        "cohort_distribution": {
            "strict_pre_onset": dict(collections.Counter(CLASS_NAMES[row["label"]] for row in strict)),
            "operational": dict(collections.Counter(CLASS_NAMES[row["label"]] for row in operational)),
        },
        "leakage_contract": "max_input_timestamp <= decision_timestamp < future_label_onset",
        "development_validation_read": False,
        "probes": {
            "current_scalars": audit_feature_set(
                records, onsets_by_session, "current_scalars", seed=args.seed
            ),
            "current_only": audit_feature_set(
                records, onsets_by_session, "current", seed=args.seed
            ),
            "causal_temporal_scalars": audit_feature_set(
                records, onsets_by_session, "temporal_scalars", seed=args.seed
            ),
            "causal_temporal": audit_feature_set(
                records, onsets_by_session, "temporal", seed=args.seed
            ),
        },
        "promotion_rule": (
            "Temporal F2 must improve route-balanced event recall or lead time at the same false-alarm "
            "budget. This train-only sweep does not authorize validation use or controller integration."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
