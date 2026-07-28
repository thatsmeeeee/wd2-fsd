#!/usr/bin/env python3
"""Audit binary calibration and ranking of offline selector score maps."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from wd2_controller.data import read_jsonl


def binary_metrics(target: np.ndarray, score: np.ndarray) -> dict[str, object]:
    order = np.argsort(-score, kind="stable")
    ranked = target[order]
    positives = int(target.sum())
    negatives = int(len(target) - positives)
    if positives and negatives:
        ranks = np.flatnonzero(ranked == 1) + 1
        auc = float((ranks.sum() - positives * (positives + 1) / 2) / (positives * negatives))
    else:
        auc = None
    bins = []
    for left, right in zip(np.linspace(0.0, 1.0, 11, endpoint=False), np.linspace(0.0, 1.0, 11)[1:]):
        selected = (score >= left) & (score <= right if right == 1.0 else score < right)
        if selected.any():
            bins.append({
                "left": float(left),
                "right": float(right),
                "count": int(selected.sum()),
                "mean_score": float(score[selected].mean()),
                "positive_rate": float(target[selected].mean()),
            })
    brier = float(np.mean((score - target) ** 2))
    ece = float(sum(item["count"] / len(target) * abs(item["mean_score"] - item["positive_rate"]) for item in bins))
    return {"examples": int(len(target)), "positives": positives, "brier": brier, "ece": ece, "auc": auc, "bins": bins}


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
    targets = {
        "route_left": np.asarray([row.get("human_route_hint") == "seek_left" for row in rows], dtype=float),
        "route_right": np.asarray([row.get("human_route_hint") == "seek_right" for row in rows], dtype=float),
        "branch_left": np.asarray([row.get("human_branch_affordance") == "left_branch" for row in rows], dtype=float),
        "branch_right": np.asarray([row.get("human_branch_affordance") == "right_branch" for row in rows], dtype=float),
    }
    values = {
        "route_left": np.asarray([row["route_scores"].get("seek_left", 0.0) for row in rows]),
        "route_right": np.asarray([row["route_scores"].get("seek_right", 0.0) for row in rows]),
        "branch_left": np.asarray([row["branch_scores"].get("left_branch", 0.0) for row in rows]),
        "branch_right": np.asarray([row["branch_scores"].get("right_branch", 0.0) for row in rows]),
    }
    result = {
        "status": "complete_offline_score_calibration_audit",
        "cases": len(rows),
        "by_score": {name: binary_metrics(targets[name], values[name]) for name in targets},
        "by_route_group": {},
        "interpretation": "Calibration is diagnostic only; no threshold is promoted from this targeted batch.",
    }
    for group in sorted({row["route_id"] for row in rows}):
        selected = np.asarray([row["route_id"] == group for row in rows])
        result["by_route_group"][group] = {
            name: binary_metrics(targets[name][selected], values[name][selected]) for name in targets
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(rows), "groups": dict(collections.Counter(row["route_id"] for row in rows))}))


if __name__ == "__main__":
    main()
