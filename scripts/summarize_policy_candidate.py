#!/usr/bin/env python3
"""Create a compact offline decision report for a policy candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_metrics(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if "overall" not in value or "offline_gate" not in value:
        raise ValueError(f"missing scorer contract in {path}")
    return value


def compact(metrics: dict) -> dict:
    overall = metrics["overall"]
    return {
        "steer_macro_f1": overall["steer_macro_f1"],
        "gain_over_persistence": overall["gain_over_persistence"],
        "steer_onset_f1": overall["steer_onset_f1"],
        "steer_release_f1": overall["steer_release_f1"],
        "brake_f1": overall["brake_f1"],
        "brake_onset_f1": overall["brake_onset_f1"],
        "false_turn_rate_on_straight": overall["false_turn_rate_on_straight"],
        "neutral_rate": overall["action_distribution"]["neutral_rate"],
        "offline_gate": metrics["offline_gate"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero-history", type=Path, required=True)
    parser.add_argument("--gated-self", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    zero = read_metrics(args.zero_history)
    gated = read_metrics(args.gated_self)
    result = {
        "status": "complete_policy_candidate_report",
        "scope": "development offline only; no holdout, live control, or release authorization",
        "candidate": {
            "zero_history": compact(zero),
            "gated_self": compact(gated),
        },
        "decision": {
            "promotable_to_guardnet_preparation": gated["offline_gate"]["status"] == "pass",
            "promotable_to_live": False,
            "reason": "gated_self must pass every offline safety check; GuardNet and live control remain separate gates.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["decision"], indent=2))


if __name__ == "__main__":
    main()
