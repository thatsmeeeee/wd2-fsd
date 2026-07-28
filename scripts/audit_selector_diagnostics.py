#!/usr/bin/env python3
"""Audit selector label prevalence, score ordering, and route-group stability.

This is deliberately diagnostic: it does not choose thresholds or enable a
controller.  Scores are joined to independent paired human labels by case_id.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from wd2_controller.data import read_jsonl


TARGETS = {
    "route_left": ("human_route_hint", "seek_left", "route_scores", "seek_left"),
    "route_right": ("human_route_hint", "seek_right", "route_scores", "seek_right"),
    "branch_left": ("human_branch_affordance", "left_branch", "branch_scores", "left_branch"),
    "branch_right": ("human_branch_affordance", "right_branch", "branch_scores", "right_branch"),
}


def auc(target: np.ndarray, score: np.ndarray) -> float | None:
    positives = int(target.sum())
    negatives = len(target) - positives
    if not positives or not negatives:
        return None
    order = np.argsort(-score, kind="stable")
    ranks = np.flatnonzero(target[order] == 1) + 1
    return float((ranks.sum() - positives * (positives + 1) / 2) / (positives * negatives))


def summarize(rows: list[dict], target_key: str) -> dict:
    label_field, positive_label, score_field, score_key = TARGETS[target_key]
    target = np.asarray([row.get(label_field) == positive_label for row in rows], dtype=float)
    score = np.asarray([row.get(score_field, {}).get(score_key, 0.0) for row in rows])
    positive = target == 1
    negative = ~positive
    return {
        "examples": len(rows),
        "positives": int(positive.sum()),
        "positive_rate": float(target.mean()) if len(target) else 0.0,
        "score_mean_positive": float(score[positive].mean()) if positive.any() else None,
        "score_mean_negative": float(score[negative].mean()) if negative.any() else None,
        "auc": auc(target, score),
        "ranking_direction": (
            "above_random" if auc(target, score) is not None and auc(target, score) > 0.5
            else "below_random" if auc(target, score) is not None and auc(target, score) < 0.5
            else "unresolved"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    labels = {row["case_id"]: row for row in read_jsonl(args.labels)}
    scores = {row["case_id"]: row for row in read_jsonl(args.scores)}
    if set(labels) != set(scores):
        raise ValueError(f"label/score case mismatch: labels={len(labels)} scores={len(scores)}")
    rows = [labels[case_id] | scores[case_id] for case_id in sorted(labels)]
    by_group = {}
    for group in sorted({row.get("route_id", "unknown") for row in rows}):
        group_rows = [row for row in rows if row.get("route_id", "unknown") == group]
        by_group[group] = {
            "cases": len(group_rows),
            "label_prevalence": {
                name: summarize(group_rows, name)["positive_rate"] for name in TARGETS
            },
            "score_quality": {name: summarize(group_rows, name) for name in TARGETS},
        }

    route_order = collections.Counter(
        tuple(sorted(row.get("route_scores", {}).items(), key=lambda pair: -pair[1]))[0][0]
        for row in rows if row.get("route_scores")
    )
    branch_order = collections.Counter(
        tuple(sorted(row.get("branch_scores", {}).items(), key=lambda pair: -pair[1]))[0][0]
        for row in rows if row.get("branch_scores")
    )
    result = {
        "status": "complete_selector_diagnostics",
        "cases": len(rows),
        "label_prevalence": {name: summarize(rows, name) for name in TARGETS},
        "candidate_ordering": {
            "route_top_score_counts": dict(route_order),
            "branch_top_score_counts": dict(branch_order),
            "interpretation": "Ordering is diagnostic; below-random directional ranking is not repaired by flipping labels or scores.",
        },
        "by_route_group": by_group,
        "decision": {
            "new_paired_batch_authorized": False,
            "reason": "Only authorize a new route-grouped batch if a measurable ordering, representation, or label-contract repair is identified.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(rows), "groups": len(by_group)}))


if __name__ == "__main__":
    main()
