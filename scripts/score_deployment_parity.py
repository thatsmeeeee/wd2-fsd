#!/usr/bin/env python3
"""Score an evaluate_deployment_parity JSONL log by session and split group."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def macro_f1(truth: list[int], prediction: list[int]) -> float:
    scores = []
    for label in (-1, 0, 1):
        true_positive = sum(t == label and p == label for t, p in zip(truth, prediction))
        false_positive = sum(t != label and p == label for t, p in zip(truth, prediction))
        false_negative = sum(t == label and p != label for t, p in zip(truth, prediction))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return sum(scores) / len(scores)


def distribution(values: list[float]) -> dict:
    ordered = sorted(values)

    def quantile(fraction: float) -> float:
        return ordered[round((len(ordered) - 1) * fraction)]

    return {
        "min": ordered[0],
        "p01": quantile(0.01),
        "p05": quantile(0.05),
        "p50": quantile(0.50),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def session_segments(rows: list[dict]) -> list[list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["session_id"]].append(row)
    return [
        sorted(values, key=lambda row: row["control_timestamp_ns"])
        for _, values in sorted(grouped.items())
    ]


def score(rows: list[dict], action_key: str) -> dict:
    truth = [int(row["target_action"]["steer"]) for row in rows]
    prediction = [int(row[action_key]["steer"]) for row in rows]
    brake_truth = [int(bool(row["target_action"]["brake_reverse"])) for row in rows]
    brake_prediction = [int(bool(row[action_key]["brake_reverse"])) for row in rows]
    persistence = [
        int(previous[2] > 0.5) - int(previous[1] > 0.5)
        for previous in (row["previous_action"] for row in rows)
    ]
    straight = max(sum(value == 0 for value in truth), 1)
    def binary_f1(actual: list[int], predicted: list[int]) -> float:
        tp = sum(a and b for a, b in zip(actual, predicted))
        fp = sum(not a and b for a, b in zip(actual, predicted))
        fn = sum(a and not b for a, b in zip(actual, predicted))
        return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    transition_truth, transition_prediction = [], []
    event_truth = {"steer_onset": [], "steer_release": [], "brake_onset": []}
    event_prediction = {"steer_onset": [], "steer_release": [], "brake_onset": []}
    run_lengths, disagreement_runs = [], []
    prediction_switches = 0
    target_switches = 0
    elapsed_minutes = 0.0
    for segment in session_segments(rows):
        segment_truth = [int(row["target_action"]["steer"]) for row in segment]
        segment_prediction = [int(row[action_key]["steer"]) for row in segment]
        segment_brake_truth = [int(bool(row["target_action"]["brake_reverse"])) for row in segment]
        segment_brake_prediction = [int(bool(row[action_key]["brake_reverse"])) for row in segment]
        segment_truth_transitions = [
            int(current != previous) for previous, current in zip(segment_truth, segment_truth[1:])
        ]
        segment_prediction_transitions = [
            int(current != previous)
            for previous, current in zip(segment_prediction, segment_prediction[1:])
        ]
        transition_truth.extend(segment_truth_transitions)
        transition_prediction.extend(segment_prediction_transitions)
        for previous, current in zip(segment_truth, segment_truth[1:]):
            event_truth["steer_onset"].append(int(previous == 0 and current != 0))
            event_truth["steer_release"].append(int(previous != 0 and current == 0))
        for previous, current in zip(segment_prediction, segment_prediction[1:]):
            event_prediction["steer_onset"].append(int(previous == 0 and current != 0))
            event_prediction["steer_release"].append(int(previous != 0 and current == 0))
        for previous, current in zip(segment_brake_truth, segment_brake_truth[1:]):
            event_truth["brake_onset"].append(int(not previous and current))
        for previous, current in zip(segment_brake_prediction, segment_brake_prediction[1:]):
            event_prediction["brake_onset"].append(int(not previous and current))
        target_switches += sum(segment_truth_transitions)
        prediction_switches += sum(segment_prediction_transitions)
        elapsed_minutes += max(
            (segment[-1]["control_timestamp_ns"] - segment[0]["control_timestamp_ns"])
            / 60_000_000_000,
            1 / 60,
        )

        current_run = 1
        for previous, current in zip(segment_prediction, segment_prediction[1:]):
            if current == previous:
                current_run += 1
            else:
                run_lengths.append(current_run)
                current_run = 1
        run_lengths.append(current_run)

        disagreement = 0
        for target, predicted in zip(segment_truth, segment_prediction):
            if target != predicted:
                disagreement += 1
            elif disagreement:
                disagreement_runs.append(disagreement)
                disagreement = 0
        if disagreement:
            disagreement_runs.append(disagreement)

    event_f1 = {
        name: binary_f1(event_truth[name], event_prediction[name])
        for name in event_truth
    }
    result = {
        "ticks": len(rows),
        "steer_macro_f1": macro_f1(truth, prediction),
        "persistence_macro_f1": macro_f1(truth, persistence),
        "gain_over_persistence": macro_f1(truth, prediction) - macro_f1(truth, persistence),
        "false_turn_rate_on_straight": sum(
            target == 0 and predicted != 0 for target, predicted in zip(truth, prediction)
        ) / straight,
        "false_turns_on_straight": sum(
            target == 0 and predicted != 0 for target, predicted in zip(truth, prediction)
        ),
        "brake_f1": binary_f1(brake_truth, brake_prediction),
        "steer_onset_f1": event_f1["steer_onset"],
        "steer_release_f1": event_f1["steer_release"],
        "brake_onset_f1": event_f1["brake_onset"],
        "steer_transition_f1_exact_tick": binary_f1(transition_truth, transition_prediction),
        "action_switches_per_minute": prediction_switches / elapsed_minutes,
        "target_action_switches_per_minute": target_switches / elapsed_minutes,
        "action_run_length_ticks": {
            "median": sorted(run_lengths)[len(run_lengths) // 2],
            "p95": sorted(run_lengths)[round((len(run_lengths) - 1) * .95)],
        },
        "disagreement_bursts_ticks": {
            "mean": sum(disagreement_runs) / max(len(disagreement_runs), 1),
            "max": max(disagreement_runs, default=0),
        },
        "action_distribution": {
            "turn_rate": sum(value != 0 for value in prediction) / len(prediction),
            "throttle_rate": sum(bool(row[action_key]["throttle"]) for row in rows) / len(rows),
            "brake_rate": sum(bool(row[action_key]["brake_reverse"]) for row in rows) / len(rows),
            "neutral_rate": sum(
                int(row[action_key]["steer"]) == 0
                and not row[action_key]["throttle"]
                and not row[action_key]["brake_reverse"]
                for row in rows
            ) / len(rows),
        },
    }

    confidence_values: dict[str, list[float]] = defaultdict(list)
    steer_margins: list[float] = []
    pedal_logits: dict[str, list[float]] = {"throttle": [], "brake_reverse": []}
    for row in rows:
        if "action_confidence" in row:
            for key, value in row["action_confidence"].items():
                confidence_values[key].append(float(value))
        elif "steer_softmax" in row:
            steering = max(float(value) for value in row["steer_softmax"])
            throttle = float(row["throttle_probability"])
            brake = float(row["brake_probability"])
            confidence_values["steering"].append(steering)
            confidence_values["throttle"].append(max(throttle, 1.0 - throttle))
            confidence_values["brake_reverse"].append(max(brake, 1.0 - brake))
            confidence_values["minimum"].append(
                min(steering, max(throttle, 1.0 - throttle), max(brake, 1.0 - brake))
            )
        if "steer_logits" in row:
            ordered_logits = sorted((float(value) for value in row["steer_logits"]), reverse=True)
            steer_margins.append(ordered_logits[0] - ordered_logits[1])
        if "pedal_logits" in row:
            pedal_logits["throttle"].append(float(row["pedal_logits"][0]))
            pedal_logits["brake_reverse"].append(float(row["pedal_logits"][1]))
    if confidence_values:
        result["action_confidence"] = {
            key: distribution(values) for key, values in sorted(confidence_values.items())
        }
    if steer_margins:
        result["logit_distribution"] = {"steering_top1_margin": distribution(steer_margins)}
        for key, values in pedal_logits.items():
            if values:
                result["logit_distribution"][key] = distribution(values)
    result["gate_reason_counts"] = dict(
        sorted((reason, sum(row.get("gate_reason") == reason for row in rows)) for reason in {
            row.get("gate_reason", "not_logged") for row in rows
        })
    )
    return result


def gate_decision(metrics: dict, args: argparse.Namespace) -> dict:
    """Apply a development-only safety screen; this never authorizes live control."""
    overall = metrics["overall"]
    checks = {
        "nondegenerate_neutral_rate": overall["action_distribution"]["neutral_rate"]
        <= args.max_neutral_rate,
        "brake_behavior": overall["brake_f1"] >= args.min_brake_f1,
        "steer_onset_behavior": overall["steer_onset_f1"] >= args.min_steer_onset_f1,
        "false_turn_bound": overall["false_turn_rate_on_straight"] <= args.max_false_turn_rate,
        "beats_persistence": overall["gain_over_persistence"] >= args.min_gain_over_persistence,
    }
    return {
        "status": "pass" if all(checks.values()) else "reject",
        "checks": checks,
        "thresholds": {
            "max_neutral_rate": args.max_neutral_rate,
            "min_brake_f1": args.min_brake_f1,
            "min_steer_onset_f1": args.min_steer_onset_f1,
            "max_false_turn_rate": args.max_false_turn_rate,
            "min_gain_over_persistence": args.min_gain_over_persistence,
        },
        "scope": "development offline diagnostic only; never a live-control authorization",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--action", choices=("raw_action", "post_gate_action"), default="post_gate_action")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-neutral-rate", type=float, default=0.98)
    parser.add_argument("--min-brake-f1", type=float, default=0.05)
    parser.add_argument("--min-steer-onset-f1", type=float, default=0.05)
    parser.add_argument("--max-false-turn-rate", type=float, default=0.25)
    parser.add_argument("--min-gain-over-persistence", type=float, default=0.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise SystemExit("Replay log has no scored control ticks")
    by_session: dict[str, list[dict]] = defaultdict(list)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
        by_group[row.get("split_group_id", row["session_id"])].append(row)
    result = {
        "protocol": {
            key: rows[0][key]
            for key in ("history_mode", "scene_mode", "minimap_mode", "target_mode")
            if key in rows[0]
        },
        "action": args.action,
        "overall": score(rows, args.action),
        "per_session": {key: score(value, args.action) for key, value in sorted(by_session.items())},
        "per_split_group": {key: score(value, args.action) for key, value in sorted(by_group.items())},
    }
    result["offline_gate"] = gate_decision(result, args)
    summary_path = args.log.with_suffix(".summary.json")
    if summary_path.exists():
        result["replay_coverage"] = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
