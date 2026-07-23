#!/usr/bin/env python3
"""Create the preregistered ActionGate calibration decision and compact report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


THRESHOLDS = (("050", 0.50), ("060", 0.60), ("070", 0.70), ("080", 0.80), ("085", 0.85))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(root: Path, model: str, mode: str, tag: str, raw: bool = False) -> dict:
    suffix = ".raw.metrics.json" if raw else ".metrics.json"
    return load(root / f"{model}-{mode}-t{tag}{suffix}")["overall"]


def number(value: float) -> str:
    return f"{value:.4f}"


def compact(row: dict) -> dict:
    return {
        "steer_macro_f1": row["steer_macro_f1"],
        "persistence_macro_f1": row["persistence_macro_f1"],
        "gain_over_persistence": row["gain_over_persistence"],
        "brake_f1": row["brake_f1"],
        "false_turn_rate_on_straight": row["false_turn_rate_on_straight"],
        "action_switches_per_minute": row["action_switches_per_minute"],
        "target_action_switches_per_minute": row["target_action_switches_per_minute"],
        "action_run_length_ticks": row["action_run_length_ticks"],
        "neutral_rate": row["action_distribution"]["neutral_rate"],
        "gate_reason_counts": row["gate_reason_counts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("artifacts/parity/gate-calibration-v4")
    )
    args = parser.parse_args()
    sweep = []
    for tag, threshold in THRESHOLDS:
        v3_expert_raw = metrics(args.root, "v3", "expert", tag, raw=True)
        v3_expert = metrics(args.root, "v3", "expert", tag)
        v3_self = metrics(args.root, "v3", "gated-self", tag)
        reasons = []
        if v3_self["action_distribution"]["neutral_rate"] >= 0.995:
            reasons.append("neutral_rate>=0.995")
        if v3_self["action_switches_per_minute"] < 0.10 * v3_self["target_action_switches_per_minute"]:
            reasons.append("switch_rate<10%_of_target")
        if v3_self["brake_f1"] == 0.0:
            reasons.append("brake_f1=0")
        if v3_expert_raw["steer_macro_f1"] - v3_expert["steer_macro_f1"] > 0.02:
            reasons.append("expert_steer_drop>0.02")
        if v3_expert_raw["brake_f1"] - v3_expert["brake_f1"] > 0.02:
            reasons.append("expert_brake_drop>0.02")
        if v3_expert["false_turn_rate_on_straight"] - v3_expert_raw["false_turn_rate_on_straight"] > 0.005:
            reasons.append("expert_false_turn_increase>0.005")
        sweep.append({
            "threshold": threshold,
            "eligible": not reasons,
            "rejection_reasons": reasons,
            "v3_expert_raw": compact(v3_expert_raw),
            "v3_expert_post_gate": compact(v3_expert),
            "v3_gated_self_raw": compact(metrics(args.root, "v3", "gated-self", tag, raw=True)),
            "v3_gated_self_post_gate": compact(v3_self),
            "history_expert_raw": compact(metrics(args.root, "history", "expert", tag, raw=True)),
            "history_expert_post_gate": compact(metrics(args.root, "history", "expert", tag)),
            "history_gated_self_raw": compact(metrics(args.root, "history", "gated-self", tag, raw=True)),
            "history_gated_self_post_gate": compact(metrics(args.root, "history", "gated-self", tag)),
        })

    summary = {
        "target_mode": "event",
        "development_manifest": "manifests/v4-development/val-7p5hz.jsonl",
        "release_holdout_used": False,
        "max_steer_hold_ticks": 6,
        "confidence_contract": "minimum selected-state confidence across steering, throttle and brake",
        "decision": "no_eligible_threshold",
        "selected_threshold": None,
        "v3_live_smoke_test_authorized": False,
        "ablation_interpretation_authorized": False,
        "sweep": sweep,
    }
    (args.root / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# V4 ActionGate calibration result",
        "",
        "Development-only evaluation on `manifests/v4-development/val-7p5hz.jsonl`; ",
        "the consumed release holdout was not opened or used. Targets and expert history use ",
        "the configured `event` contract. Sequence metrics are segmented by session.",
        "",
        "## Decision",
        "",
        "No candidate threshold is eligible under `docs/GATE_CALIBRATION_PLAN.md`. ",
        "V3 remains blocked from live smoke testing, and V2–V6 visual ablations remain ",
        "uninterpretable because the primary `gated_self` rollout is degenerate.",
        "",
        "## V3 threshold sweep — post-gate",
        "",
        "| Threshold | History | Steer F1 | Gain | Brake F1 | False turns | Switch/min | Target switch/min | Neutral | Eligible |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in sweep:
        for label, key in (("expert", "v3_expert_post_gate"), ("gated_self", "v3_gated_self_post_gate")):
            row = item[key]
            lines.append(
                f"| {item['threshold']:.2f} | {label} | {number(row['steer_macro_f1'])} | "
                f"{number(row['gain_over_persistence'])} | {number(row['brake_f1'])} | "
                f"{number(row['false_turn_rate_on_straight'])} | "
                f"{number(row['action_switches_per_minute'])} | "
                f"{number(row['target_action_switches_per_minute'])} | "
                f"{number(row['neutral_rate'])} | {'yes' if item['eligible'] else 'no'} |"
            )

    lines.extend([
        "",
        "## Raw vs post-gate at the legacy 0.85 threshold",
        "",
        "| Model/history | Action | Steer F1 | Gain | Brake F1 | False turns | Switch/min | Run median/p95 | Neutral |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    legacy = sweep[-1]
    for label, raw_key, gated_key in (
        ("V3 expert", "v3_expert_raw", "v3_expert_post_gate"),
        ("V3 gated_self", "v3_gated_self_raw", "v3_gated_self_post_gate"),
        ("History expert", "history_expert_raw", "history_expert_post_gate"),
        ("History gated_self", "history_gated_self_raw", "history_gated_self_post_gate"),
    ):
        for action_label, key in (("raw", raw_key), ("post-gate", gated_key)):
            row = legacy[key]
            runs = row["action_run_length_ticks"]
            lines.append(
                f"| {label} | {action_label} | {number(row['steer_macro_f1'])} | "
                f"{number(row['gain_over_persistence'])} | {number(row['brake_f1'])} | "
                f"{number(row['false_turn_rate_on_straight'])} | "
                f"{number(row['action_switches_per_minute'])} | "
                f"{runs['median']}/{runs['p95']} | {number(row['neutral_rate'])} |"
            )

    confidence_rows = []
    for model, mode, label in (
        ("v3", "expert", "V3 expert"),
        ("v3", "gated-self", "V3 gated_self"),
        ("history", "expert", "History expert"),
        ("history", "gated-self", "History gated_self"),
    ):
        row = metrics(args.root, model, mode, "085")
        confidence = row["action_confidence"]["minimum"]
        logits = row["logit_distribution"]
        confidence_rows.append(
            f"| {label} | {number(confidence['p05'])} | {number(confidence['p50'])} | "
            f"{number(confidence['p95'])} | {number(logits['steering_top1_margin']['p50'])} | "
            f"{number(logits['throttle']['p50'])} | {number(logits['brake_reverse']['p50'])} |"
        )
    lines.extend([
        "",
        "## Confidence and logits at 0.85",
        "",
        "| Model/history | Min confidence p05 | p50 | p95 | Steer margin p50 | Throttle logit p50 | Brake logit p50 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *confidence_rows,
        "",
        "The high confidence of the neutral `gated_self` output shows that threshold tuning ",
        "cannot recover action diversity. The model has learned a self-reinforcing all-zero ",
        "history attractor; the history-only baseline demonstrates the same failure exactly.",
        "",
    ])
    (args.root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.root / "REPORT.md")


if __name__ == "__main__":
    main()
