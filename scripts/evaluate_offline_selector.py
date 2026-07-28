#!/usr/bin/env python3
"""Evaluate offline route/screen selector scores on paired labels."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from wd2_controller.data import read_jsonl
from wd2_controller.offline_selector import SelectorConfig, select_route_branch


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if not total:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    radius = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return max(0.0, centre - radius), min(1.0, centre + radius)


def target(row: dict) -> str:
    pair = (row.get("human_route_hint"), row.get("human_branch_affordance"))
    return {("seek_left", "left_branch"): "confirm_left", ("seek_right", "right_branch"): "confirm_right"}.get(pair, "abstain")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route-threshold", type=float, default=0.70)
    parser.add_argument("--branch-threshold", type=float, default=0.70)
    parser.add_argument("--branch-margin", type=float, default=0.10)
    parser.add_argument("--allow-right", action="store_true")
    args = parser.parse_args()
    scores = {row["case_id"]: row for row in read_jsonl(args.scores)}
    labels = read_jsonl(args.labels)
    config = SelectorConfig(args.route_threshold, args.branch_threshold, args.branch_margin, args.allow_right)
    decisions = []
    for row in labels:
        score_row = scores.get(row["case_id"])
        if score_row is None:
            raise ValueError(f"missing score row: {row['case_id']}")
        decision = select_route_branch(score_row.get("route_scores", {}), score_row.get("branch_scores", {}), config)
        decisions.append((row, decision, target(row)))
    accepted = [(row, decision, expected) for row, decision, expected in decisions if decision.accepted]
    correct = [(row, decision, expected) for row, decision, expected in accepted if decision.recommendation == expected]
    by_route = {}
    for route in sorted({row.get("route_id") for row, _, _ in decisions}):
        subset = [(row, decision, expected) for row, decision, expected in decisions if row.get("route_id") == route]
        accepted_route = [item for item in subset if item[1].accepted]
        correct_route = [item for item in accepted_route if item[1].recommendation == item[2]]
        low, high = wilson(len(correct_route), len(accepted_route))
        by_route[route] = {"cases": len(subset), "accepted": len(accepted_route), "coverage": len(accepted_route) / max(1, len(subset)), "precision": len(correct_route) / max(1, len(accepted_route)), "precision_wilson_95": [low, high]}
    reasons = collections.Counter(decision.reason for _, decision, _ in decisions)
    low, high = wilson(len(correct), len(accepted))
    result = {
        "status": "complete_offline_selector_audit",
        "input_contract": "paired route hint + current screen branch; no actions, A/D, future frames, or live executor",
        "config": {
            "route_threshold": args.route_threshold,
            "branch_threshold": args.branch_threshold,
            "branch_margin": args.branch_margin,
            "allow_right": args.allow_right,
        },
        "cases": len(decisions),
        "accepted": len(accepted),
        "coverage": len(accepted) / max(1, len(decisions)),
        "accepted_precision": len(correct) / max(1, len(accepted)),
        "accepted_precision_wilson_95": [low, high],
        "false_confirmations": len(accepted) - len(correct),
        "decision_reasons": dict(reasons),
        "by_route": by_route,
        "promotion_rule": "offline diagnostic only; no promotion without independent route-group precision and adequate right-branch count",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
