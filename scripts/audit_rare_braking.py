#!/usr/bin/env python3
"""Audit rare-brake behavior in an offline deployment replay JSONL log.

This is diagnostic only. It does not retrain, alter checkpoints, or authorize
control. ``hard_brake`` is operationally defined here as a labeled brake run
lasting at least two deployment ticks (about 267 ms at 7.5 Hz).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable


THRESHOLDS = (0.50, 0.70, 0.80, 0.90, 0.95, 0.98)


def f1(truth: Iterable[int], prediction: Iterable[int]) -> float:
    values = list(zip(truth, prediction))
    tp = sum(a == 1 and b == 1 for a, b in values)
    fp = sum(a == 0 and b == 1 for a, b in values)
    fn = sum(a == 1 and b == 0 for a, b in values)
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def precision_recall(truth: list[int], prediction: list[int]) -> tuple[float, float]:
    tp = sum(a == 1 and b == 1 for a, b in zip(truth, prediction))
    fp = sum(a == 0 and b == 1 for a, b in zip(truth, prediction))
    fn = sum(a == 1 and b == 0 for a, b in zip(truth, prediction))
    return (tp / max(tp + fp, 1), tp / max(tp + fn, 1))


def runs(values: list[int]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    start = None
    for index, value in enumerate(values + [0]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            result.append((start, index - 1))
            start = None
    return result


def event_vector(values: list[int], kind: str) -> list[int]:
    result = [0] * len(values)
    for previous, current in zip(range(-1, len(values) - 1), range(len(values))):
        before = values[previous] if previous >= 0 else 0
        if kind == "onset":
            result[current] = int(not before and values[current])
        elif kind == "release":
            result[current] = int(before and not values[current])
        else:
            raise ValueError(kind)
    return result


def ordered_segments(rows: list[dict]) -> list[list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["session_id"]].append(row)
    return [sorted(values, key=lambda row: row["control_timestamp_ns"])
            for _, values in sorted(grouped.items())]


def binary_metrics(truth: list[int], prediction: list[int], duration_minutes: float) -> dict:
    precision, recall = precision_recall(truth, prediction)
    false_positive = sum(not actual and predicted for actual, predicted in zip(truth, prediction))
    return {
        "ticks": len(truth),
        "positive_ticks": sum(truth),
        "predicted_positive_ticks": sum(prediction),
        "precision": precision,
        "recall": recall,
        "f1": f1(truth, prediction),
        "false_brakes_per_minute": false_positive / max(duration_minutes, 1 / 60),
    }


def audit(rows: list[dict], threshold: float) -> dict:
    segments = ordered_segments(rows)
    all_truth: list[int] = []
    all_prediction: list[int] = []
    all_onset_truth: list[int] = []
    all_onset_prediction: list[int] = []
    all_release_truth: list[int] = []
    all_release_prediction: list[int] = []
    continuation_truth: list[int] = []
    continuation_prediction: list[int] = []
    hard_truth = hard_prediction = 0
    hard_detected = hard_missed = 0
    false_throttle = false_steer = 0
    duration_minutes = 0.0
    lead_times: list[float] = []
    session_result: dict[str, dict] = {}

    for segment in segments:
        truth = [int(bool(row["target_action"]["brake_reverse"])) for row in segment]
        probabilities = [float(row.get("brake_probability", 0.0)) for row in segment]
        prediction = [int(value >= threshold) for value in probabilities]
        onset_truth, onset_prediction = event_vector(truth, "onset"), event_vector(prediction, "onset")
        release_truth, release_prediction = event_vector(truth, "release"), event_vector(prediction, "release")
        target_runs = runs(truth)
        predicted_runs = runs(prediction)
        target_hard = [run for run in target_runs if run[1] - run[0] + 1 >= 2]
        predicted_hard = [run for run in predicted_runs if run[1] - run[0] + 1 >= 2]
        matched = sum(any(start <= end and other_end >= other_start
                          for other_start, other_end in predicted_hard)
                      for start, end in target_hard)
        hard_truth += len(target_hard)
        hard_prediction += len(predicted_hard)
        hard_detected += matched
        hard_missed += len(target_hard) - matched
        segment_duration_minutes = max(
            (segment[-1]["control_timestamp_ns"] - segment[0]["control_timestamp_ns"])
            / 60_000_000_000,
            1 / 60,
        )
        duration_minutes += segment_duration_minutes
        for start, _ in target_runs:
            candidate = next((index for index in range(max(0, start - 10), start + 1)
                              if prediction[index]), None)
            if candidate is not None:
                lead_times.append((start - candidate) / 7.5)
        false_throttle += sum(
            predicted and row["target_action"].get("throttle", 0)
            for predicted, row in zip(prediction, segment)
        )
        false_steer += sum(
            predicted and row["target_action"].get("steer", 0) == 0
            for predicted, row in zip(prediction, segment)
        )
        all_truth.extend(truth)
        all_prediction.extend(prediction)
        all_onset_truth.extend(onset_truth)
        all_onset_prediction.extend(onset_prediction)
        all_release_truth.extend(release_truth)
        all_release_prediction.extend(release_prediction)
        continuation_truth.extend([actual for actual, onset in zip(truth, onset_truth) if not onset])
        continuation_prediction.extend([predicted for predicted, onset in zip(prediction, onset_prediction) if not onset])
        session_result[segment[0]["session_id"]] = {
            "split_group_id": segment[0].get("split_group_id", segment[0]["session_id"]),
            "duration_minutes": segment_duration_minutes,
            "brake": binary_metrics(truth, prediction, segment_duration_minutes),
            "brake_onset_f1": f1(onset_truth, onset_prediction),
            "brake_release_f1": f1(release_truth, release_prediction),
            "continuation_f1": f1(
                [actual for actual, onset in zip(truth, onset_truth) if not onset],
                [predicted for predicted, onset in zip(prediction, onset_prediction) if not onset],
            ),
            "hard_brakes": {"labeled": len(target_hard), "predicted": len(predicted_hard), "detected": matched},
        }

    group_rows: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        group_rows[row.get("split_group_id", row["session_id"])].append(row)
    groups = {group: audit_group(values, threshold) for group, values in sorted(group_rows.items())}
    return {
        "threshold": threshold,
        "hard_brake_definition": "labeled or predicted brake run >= 2 deployment ticks at 7.5 Hz",
        "overall": {
            "brake": binary_metrics(all_truth, all_prediction, duration_minutes),
            "brake_onset_f1": f1(all_onset_truth, all_onset_prediction),
            "brake_release_f1": f1(all_release_truth, all_release_prediction),
            "continuation_f1": f1(continuation_truth, continuation_prediction),
            "hard_brakes": {"labeled": hard_truth, "predicted": hard_prediction,
                            "detected": hard_detected, "missed": hard_missed,
                            "recall": hard_detected / max(hard_truth, 1)},
            "lead_time_seconds": {
                "matched_events": len(lead_times),
                "mean": sum(lead_times) / max(len(lead_times), 1),
                "median": sorted(lead_times)[len(lead_times) // 2] if lead_times else None,
            },
            "false_brake_interference": {
                "with_target_throttle_ticks": false_throttle,
                "on_target_straight_ticks": false_steer,
            },
        },
        "per_session": session_result,
        "per_route_group": groups,
    }


def audit_group(rows: list[dict], threshold: float) -> dict:
    rows = sorted(rows, key=lambda row: row["control_timestamp_ns"])
    truth = [int(bool(row["target_action"]["brake_reverse"])) for row in rows]
    prediction = [int(float(row.get("brake_probability", 0.0)) >= threshold) for row in rows]
    duration = max((rows[-1]["control_timestamp_ns"] - rows[0]["control_timestamp_ns"]) / 60_000_000_000, 1 / 60)
    return binary_metrics(truth, prediction, duration)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise SystemExit("Replay log has no rows")
    result = {
        "status": "offline_rare_braking_audit",
        "source": str(args.log),
        "protocol": {key: rows[0].get(key) for key in ("history_mode", "target_mode")},
        "thresholds": {str(threshold): audit(rows, threshold) for threshold in THRESHOLDS},
        "scope": "development offline diagnostic only; no training, holdout, or live authorization",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "ticks": len(rows), "thresholds": len(THRESHOLDS)}, indent=2))


if __name__ == "__main__":
    main()
