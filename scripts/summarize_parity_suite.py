#!/usr/bin/env python3
"""Write a compact raw/post-gate table for a completed parity suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


RUNS = (
    ("B1", "history-expert"),
    ("B2", "history-gated_self"),
    ("V0", "v0-expert"),
    ("V1", "v1-gated-self"),
    ("V2", "v2-joint-shuffle"),
    ("V3", "v3-scene-shuffle"),
    ("V4", "v4-map-shuffle-masked"),
    ("V5", "v5-zero-visual-masked"),
    ("V6", "v6-zero-history"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--diagnostic-threshold", type=float, required=True)
    args = parser.parse_args()
    rows = []
    for run_id, name in RUNS:
        for action, suffix in (("raw", ".raw.metrics.json"), ("post-gate", ".metrics.json")):
            metric = json.loads((args.root / f"{name}{suffix}").read_text(encoding="utf-8"))["overall"]
            rows.append({
                "id": run_id,
                "name": name,
                "action": action,
                "steer_macro_f1": metric["steer_macro_f1"],
                "gain_over_persistence": metric["gain_over_persistence"],
                "brake_f1": metric["brake_f1"],
                "false_turn_rate_on_straight": metric["false_turn_rate_on_straight"],
                "action_switches_per_minute": metric["action_switches_per_minute"],
                "target_action_switches_per_minute": metric["target_action_switches_per_minute"],
                "neutral_rate": metric["action_distribution"]["neutral_rate"],
                "run_length_median": metric["action_run_length_ticks"]["median"],
                "run_length_p95": metric["action_run_length_ticks"]["p95"],
            })
    summary = {
        "target_mode": "event",
        "diagnostic_threshold": args.diagnostic_threshold,
        "threshold_promoted": False,
        "ablation_interpretation_authorized": False,
        "reason": "V1 gated_self is degenerate under the preregistered criteria",
        "rows": rows,
    }
    (args.root / "suite_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Corrected V4 parity suite",
        "",
        f"This suite uses event targets, component-aware ActionGate confidence and the diagnostic lower-bound threshold `{args.diagnostic_threshold:.2f}`.",
        "The threshold is not promoted. V1 remains degenerate, so V2–V6 are implementation diagnostics only and must not be interpreted as visual-feature value.",
        "",
        "| ID | Action | Steer F1 | Gain | Brake F1 | False turns | Switch/min | Neutral | Run median/p95 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['id']} | {row['action']} | {row['steer_macro_f1']:.4f} | "
            f"{row['gain_over_persistence']:.4f} | {row['brake_f1']:.4f} | "
            f"{row['false_turn_rate_on_straight']:.4f} | "
            f"{row['action_switches_per_minute']:.2f} | {row['neutral_rate']:.4f} | "
            f"{row['run_length_median']}/{row['run_length_p95']} |"
        )
    (args.root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.root / "REPORT.md")


if __name__ == "__main__":
    main()
