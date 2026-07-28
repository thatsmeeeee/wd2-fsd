#!/usr/bin/env python3
"""Summarize blinded temporal braking labels without authorizing a new run."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from wd2_controller.data import read_jsonl


LABEL_FIELDS = (
    "human_brake_necessity",
    "human_brake_phase",
    "human_visual_cue",
    "human_action_interaction",
)


def distribution(rows: list[dict], field: str) -> dict[str, int]:
    return dict(sorted(collections.Counter(str(row[field]) for row in rows).items()))


def label_summary(rows: list[dict]) -> dict:
    return {
        "cases": len(rows),
        "distributions": {
            field: distribution(rows, field)
            for field in LABEL_FIELDS
        },
    }


def summarize(queue: dict, labels: list[dict]) -> dict:
    cases = {str(case["case_id"]): case for case in queue["cases"]}
    label_index: dict[str, dict] = {}
    duplicates = []
    unknown = []
    for row in labels:
        case_id = str(row["case_id"])
        if case_id not in cases:
            unknown.append(case_id)
            continue
        if case_id in label_index:
            duplicates.append(case_id)
            continue
        label_index[case_id] = {**cases[case_id], **row}
    reviewed = list(label_index.values())
    by_group = collections.defaultdict(list)
    by_reason = collections.defaultdict(list)
    for row in reviewed:
        by_group[str(row["split_group_id"])].append(row)
        for reason in row["audit_reasons"]:
            by_reason[str(reason)].append(row)

    applies = [
        row
        for row in reviewed
        if row["human_brake_necessity"] in {"required", "optional"}
    ]
    supervised_candidates = [
        row
        for row in applies
        if row["human_brake_phase"] != "uncertain"
        and row["human_visual_cue"] not in {"no_visible_cue", "uncertain"}
        and row["human_action_interaction"] != "uncertain"
    ]
    no_visual_cue = [
        row for row in applies if row["human_visual_cue"] == "no_visible_cue"
    ]
    confirmed_false_brakes = [
        row
        for row in reviewed
        if "predicted brake on non-brake label" in row["audit_reasons"]
        and row["human_brake_necessity"] == "no_brake"
    ]
    remaining = len(cases) - len(reviewed)
    return {
        "status": (
            "ready_for_human_v9_decision"
            if remaining == 0 and not duplicates and not unknown
            else "labels_incomplete_or_invalid"
        ),
        "scope": (
            "offline temporal label audit only; this summary does not authorize "
            "training, collection, GuardNet, holdout access, or live control"
        ),
        "coverage": {
            "queue_cases": len(cases),
            "reviewed_cases": len(reviewed),
            "remaining_cases": remaining,
            "duplicate_label_case_ids": sorted(set(duplicates)),
            "unknown_label_case_ids": sorted(set(unknown)),
        },
        "overall": label_summary(reviewed),
        "by_split_group": {
            group: label_summary(group_rows)
            for group, group_rows in sorted(by_group.items())
        },
        "by_audit_reason": {
            reason: label_summary(reason_rows)
            for reason, reason_rows in sorted(by_reason.items())
        },
        "decision_slices": {
            "braking_applies": len(applies),
            "supervised_visual_temporal_candidates": len(supervised_candidates),
            "braking_applies_but_no_visible_cue": len(no_visual_cue),
            "confirmed_false_brakes": len(confirmed_false_brakes),
        },
        "decision_rule": (
            "Design a bounded V9 comparison only after complete labels show a "
            "recoverable visual-temporal slice in each split_group_id. Keep "
            "no-visible-cue cases diagnostic, retain confirmed false brakes as hard "
            "negatives, and do not infer safety from aggregate counts alone."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    queue = json.loads(args.queue.read_text(encoding="utf-8"))
    report = summarize(queue, read_jsonl(args.labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["coverage"], indent=2))


if __name__ == "__main__":
    main()
