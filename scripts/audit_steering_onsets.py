#!/usr/bin/env python3
"""Audit directional steering-onset errors in a deployment-parity replay log."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def segments(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    by_session: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_session[row["session_id"]].append(row)
    return [
        (session_id, sorted(values, key=lambda row: row["control_timestamp_ns"]))
        for session_id, values in sorted(by_session.items())
    ]


def onset_events(rows: list[dict], action_key: str) -> list[dict]:
    events = []
    previous = 0
    for index, row in enumerate(rows):
        steer = int(row[action_key]["steer"])
        if previous == 0 and steer != 0:
            events.append({"index": index, "steer": steer})
        previous = steer
    return events


def f1(true_positive: int, false_positive: int, false_negative: int) -> float:
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else 2 * true_positive / denominator


def empty_summary() -> dict:
    return {
        "target_onsets": 0,
        "predicted_onsets": 0,
        "exact_true_positive": 0,
        "exact_false_positive": 0,
        "exact_false_negative": 0,
        "exact_f1": 0.0,
        "timing_matches": 0,
        "missed_within_window": 0,
        "early_matches": 0,
        "on_time_matches": 0,
        "late_matches": 0,
        "lead_ticks": [],
    }


def add_events(
    summary: dict,
    target: list[dict],
    predicted: list[dict],
    early_ticks: int,
    late_ticks: int,
) -> None:
    summary["target_onsets"] += len(target)
    summary["predicted_onsets"] += len(predicted)
    target_keys = Counter((event["index"], event["steer"]) for event in target)
    predicted_keys = Counter((event["index"], event["steer"]) for event in predicted)
    exact_true_positive = sum((target_keys & predicted_keys).values())
    summary["exact_true_positive"] += exact_true_positive
    summary["exact_false_positive"] += len(predicted) - exact_true_positive
    summary["exact_false_negative"] += len(target) - exact_true_positive

    unused = set(range(len(predicted)))
    for event in target:
        eligible = [
            candidate_index
            for candidate_index in unused
            if predicted[candidate_index]["steer"] == event["steer"]
            and -early_ticks <= predicted[candidate_index]["index"] - event["index"] <= late_ticks
        ]
        if not eligible:
            summary["missed_within_window"] += 1
            continue
        candidate_index = min(
            eligible,
            key=lambda value: (
                abs(predicted[value]["index"] - event["index"]),
                predicted[value]["index"],
            ),
        )
        unused.remove(candidate_index)
        lead_ticks = event["index"] - predicted[candidate_index]["index"]
        summary["timing_matches"] += 1
        summary["lead_ticks"].append(lead_ticks)
        if lead_ticks > 0:
            summary["early_matches"] += 1
        elif lead_ticks < 0:
            summary["late_matches"] += 1
        else:
            summary["on_time_matches"] += 1


def add_segment(summary: dict, rows: list[dict], action_key: str, early_ticks: int, late_ticks: int) -> tuple[list[dict], list[dict]]:
    target = onset_events(rows, "target_action")
    predicted = onset_events(rows, action_key)
    add_events(summary, target, predicted, early_ticks, late_ticks)
    return target, predicted


def finish(summary: dict) -> dict:
    lead_ticks = sorted(summary.pop("lead_ticks"))
    summary["exact_f1"] = f1(
        summary["exact_true_positive"],
        summary["exact_false_positive"],
        summary["exact_false_negative"],
    )
    summary["lead_ticks"] = (
        {
            "min": lead_ticks[0],
            "p50": lead_ticks[len(lead_ticks) // 2],
            "max": lead_ticks[-1],
            "mean": sum(lead_ticks) / len(lead_ticks),
        }
        if lead_ticks
        else None
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--action", choices=("raw_action", "post_gate_action"), default="raw_action")
    parser.add_argument("--early-ticks", type=int, default=6)
    parser.add_argument("--late-ticks", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.early_ticks < 0 or args.late_ticks < 0:
        raise SystemExit("timing windows must be non-negative")
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise SystemExit("replay log has no scored control ticks")

    overall = empty_summary()
    by_session = {session_id: empty_summary() for session_id, _ in segments(rows)}
    by_direction = {"left": empty_summary(), "right": empty_summary()}
    for session_id, session_rows in segments(rows):
        target, predicted = add_segment(
            overall, session_rows, args.action, args.early_ticks, args.late_ticks
        )
        add_events(by_session[session_id], target, predicted, args.early_ticks, args.late_ticks)
        for direction, steer in (("left", -1), ("right", 1)):
            add_events(
                by_direction[direction],
                [event for event in target if event["steer"] == steer],
                [event for event in predicted if event["steer"] == steer],
                args.early_ticks,
                args.late_ticks,
            )

    result = {
        "status": "complete",
        "scope": "development replay diagnostic only; no holdout or live-control authorization",
        "source_log": str(args.log),
        "action": args.action,
        "method": {
            "target": "event-label steering onset: previous steer is neutral and current steer is non-neutral",
            "exact_metric": "directional predicted onset must occur on the target tick",
            "timing_match": "greedy same-direction match within the stated window; a positive lead means prediction was early",
            "early_window_ticks": args.early_ticks,
            "late_window_ticks": args.late_ticks,
            "control_hz": rows[0].get("rate_hz", 7.5),
        },
        "overall": finish(overall),
        "per_session": {key: finish(value) for key, value in sorted(by_session.items())},
        "per_direction": {key: finish(value) for key, value in sorted(by_direction.items())},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
