#!/usr/bin/env python3
"""Honest open-loop baselines for an action manifest.

Raw accuracy is misleading in driving data because keys are held for long
periods. This reports macro-F1, including a repeat-previous-action baseline.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def macro_f1(truth: list[int], prediction: list[int], labels: list[int]) -> float:
    scores = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, prediction))
        fp = sum(t != label and p == label for t, p in zip(truth, prediction))
        fn = sum(t == label and p != label for t, p in zip(truth, prediction))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return sum(scores) / len(scores)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line]
    rows.sort(key=lambda row: (row["session_id"], row["frame_receipt_ts_ns"]))
    steer = [row["action"]["steer"] for row in rows]
    majority = collections.Counter(steer).most_common(1)[0][0] if steer else 0
    majority_prediction = [majority] * len(rows)
    previous_prediction, last_by_session = [], {}
    for row in rows:
        session = row["session_id"]
        previous_prediction.append(last_by_session.get(session, 0))
        last_by_session[session] = row["action"]["steer"]
    print(json.dumps({
        "frames": len(rows),
        "steer_distribution": dict(sorted(collections.Counter(steer).items())),
        "majority_steer": majority,
        "majority_macro_f1": round(macro_f1(steer, majority_prediction, [-1, 0, 1]), 4),
        "repeat_previous_macro_f1": round(macro_f1(steer, previous_prediction, [-1, 0, 1]), 4),
        "repeat_previous_accuracy": round(
            sum(t == p for t, p in zip(steer, previous_prediction)) / len(steer), 4
        ) if steer else 0.0,
    }, indent=2))


if __name__ == "__main__":
    main()
