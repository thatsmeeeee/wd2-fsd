#!/usr/bin/env python3
"""Audit alignment between high-level route intent and current screen affordance."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from wd2_controller.data import read_jsonl


ROUTE_LABELS = ("arrived", "keep_road", "seek_left", "seek_right", "turnaround", "uncertain")
BRANCH_LABELS = ("follow_current", "left_branch", "right_branch", "multiple_complex", "blocked_recovery", "uncertain")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-labels", type=Path, action="append", required=True)
    parser.add_argument("--branch-labels", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    route = {}
    for path in args.route_labels:
        for row in read_jsonl(path):
            if row["case_id"] in route:
                raise ValueError(f"duplicate route label: {row['case_id']}")
            route[row["case_id"]] = row
    branch = {}
    for path in args.branch_labels:
        for row in read_jsonl(path):
            if row["case_id"] in branch:
                raise ValueError(f"duplicate branch label: {row['case_id']}")
            branch[row["case_id"]] = row
    pairs = [(route[key]["human_route_hint"], branch[key]["human_branch_affordance"])
             for key in sorted(set(route) & set(branch))]
    matrix = collections.Counter(pairs)

    def gate(route_label: str, branch_label: str) -> bool:
        return (route_label == "seek_left" and branch_label == "left_branch") or (
            route_label == "seek_right" and branch_label == "right_branch"
        )

    accepted = [pair for pair in pairs if gate(*pair)]
    by_direction = {}
    for direction, visible in (("seek_left", "left_branch"), ("seek_right", "right_branch")):
        candidates = [pair for pair in pairs if pair[0] == direction]
        confirmations = [pair for pair in candidates if pair[1] == visible]
        by_direction[direction] = {
            "route_hint_cases": len(candidates),
            "screen_confirmed_cases": len(confirmations),
            "route_hint_precision_for_current_branch": len(confirmations) / max(1, len(candidates)),
            "confirmed_coverage_of_pairs": len(confirmations) / max(1, len(pairs)),
        }
    result = {
        "status": "complete_alignment_audit",
        "route_label_contract": "vision_first_route_hint_v1",
        "branch_label_contract": "screen_only_branch_affordance_v1",
        "pairs": len(pairs),
        "label_matrix_route_rows_branch_cols": {
            route_label: {branch_label: matrix[(route_label, branch_label)] for branch_label in BRANCH_LABELS}
            for route_label in ROUTE_LABELS
        },
        "confirmation_gate": "accept only seek_left+left_branch or seek_right+right_branch; otherwise abstain",
        "accepted_confirmations": len(accepted),
        "accepted_coverage": len(accepted) / max(1, len(pairs)),
        "by_direction": by_direction,
        "interpretation": "Route intent and current visible branch are not interchangeable targets; confirmation must abstain when the branch is not currently visible.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
