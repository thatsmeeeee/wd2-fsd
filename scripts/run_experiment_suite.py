#!/usr/bin/env python3
"""Run a staged, resumable train/validation tournament and final seed confirmation."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent.parent


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_logged(command: list[str], *, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(command), flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n+ " + " ".join(command) + "\n")
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            process.wait()
            raise
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


def prepare_config(run_dir: Path, config: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    config_text = yaml.safe_dump(config, sort_keys=False)
    digest = hashlib.sha256(config_text.encode()).hexdigest()
    config_path = run_dir / "resolved_config.yaml"
    digest_path = run_dir / "config.sha256"
    if digest_path.exists() and digest_path.read_text(encoding="utf-8").strip() != digest:
        raise SystemExit(
            f"Configuration changed for existing run {run_dir}. Use a new suite output_dir "
            "instead of mixing incompatible results."
        )
    config_path.write_text(config_text, encoding="utf-8")
    digest_path.write_text(digest + "\n", encoding="utf-8")
    return config_path


def run_experiment(
    *,
    stage: str,
    experiment_id: str,
    description: str,
    config: dict[str, Any],
    run_dir: Path,
    train_manifest: Path,
    val_manifest: Path,
    latency_runs: int,
    env: dict[str, str],
    status_path: Path,
    dry_run: bool,
    run_number: int,
    total_runs: int,
) -> dict[str, Any]:
    config_path = run_dir / "resolved_config.yaml"
    checkpoint = run_dir / "best.pt"
    val_metrics_path = run_dir / "val_metrics.json"
    latency_path = run_dir / "latency.json"
    train_command = [
        sys.executable,
        "-m",
        "wd2_controller.train",
        "--config",
        str(config_path),
        "--train-manifest",
        str(train_manifest),
        "--val-manifest",
        str(val_manifest),
        "--output",
        str(run_dir),
    ]
    eval_command = [
        sys.executable,
        "scripts/evaluate_model.py",
        "--checkpoint",
        str(checkpoint),
        "--manifest",
        str(val_manifest),
        "--config",
        str(config_path),
        "--output",
        str(val_metrics_path),
    ]
    latency_command = [
        sys.executable,
        "scripts/benchmark_checkpoint.py",
        "--checkpoint",
        str(checkpoint),
        "--clip-length",
        str(config["data"]["clip_length"]),
        "--runs",
        str(latency_runs),
        "--output",
        str(latency_path),
    ]
    if dry_run:
        print(f"[{stage}/{experiment_id}] {description}")
        print("  " + " ".join(train_command))
        return {"config": config, "run_dir": str(run_dir)}

    config_path = prepare_config(run_dir, config)
    write_json(status_path, {
        "status": "running",
        "stage": stage,
        "experiment": experiment_id,
        "run_dir": str(run_dir),
        "run_number": run_number,
        "total_runs": total_runs,
    })
    if not val_metrics_path.exists():
        if not checkpoint.exists() or not (run_dir / "progress.json").exists():
            run_logged(train_command, log_path=run_dir / "train.log", env=env)
        else:
            progress = read_json(run_dir / "progress.json")
            if progress.get("status") != "complete":
                run_logged(train_command, log_path=run_dir / "train.log", env=env)
        run_logged(eval_command, log_path=run_dir / "evaluation.log", env=env)
    if not latency_path.exists():
        run_logged(latency_command, log_path=run_dir / "latency.log", env=env)
    metrics = read_json(val_metrics_path)
    latency = read_json(latency_path)
    return {
        "stage": stage,
        "experiment": experiment_id,
        "description": description,
        "run_dir": str(run_dir),
        "config_path": str(config_path),
        "config": config,
        "val": metrics,
        "latency": latency,
    }


def ranking_key(record: dict[str, Any], metric: str) -> tuple[float, float, float]:
    val = record["val"]
    brake = val.get("pedal_f1", {}).get("brake", 0.0)
    latency = record.get("latency", {}).get("p95_ms", float("inf"))
    return float(val.get(metric, -1.0)), float(brake), -float(latency)


def write_leaderboard(output_dir: Path, records: list[dict[str, Any]], metric: str) -> None:
    rows = []
    for record in records:
        if "val" not in record:
            continue
        val = record["val"]
        rows.append({
            "stage": record["stage"],
            "experiment": record["experiment"],
            "val_macro_f1": round(val.get("steer_macro_f1", 0.0), 6),
            "gain_over_repeat": round(val.get("macro_f1_gain_over_repeat", 0.0), 6),
            "transition_f1": round(val.get("transition_f1", 0.0), 6),
            "false_turn_rate": round(val.get("false_turn_rate_on_straight", 0.0), 6),
            "brake_f1": round(val.get("pedal_f1", {}).get("brake", 0.0), 6),
            "p95_ms": record.get("latency", {}).get("p95_ms", ""),
            "run_dir": record["run_dir"],
        })
    rows.sort(key=lambda row: row["val_macro_f1"], reverse=True)
    csv_path = output_dir / "leaderboard.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    markdown = [
        "| stage | experiment | val macro-F1 | gain vs repeat | transition F1 | false-turn rate | brake F1 | p95 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['stage']} | {row['experiment']} | {row['val_macro_f1']:.4f} | "
            f"{row['gain_over_repeat']:+.4f} | {row['transition_f1']:.4f} | "
            f"{row['false_turn_rate']:.4f} | {row['brake_f1']:.4f} | {row['p95_ms']} |"
        )
    (output_dir / "leaderboard.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, default=Path("configs/experiments/v3_suite.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    suite_path = (ROOT / args.suite).resolve() if not args.suite.is_absolute() else args.suite
    suite = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    base_path = ROOT / suite["base_config"]
    base_config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    output_dir = ROOT / suite["output_dir"]
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = ROOT / suite["train_manifest"]
    val_manifest = ROOT / suite["val_manifest"]
    benchmark_manifest = ROOT / suite["benchmark_manifest"]
    for path in (train_manifest, val_manifest, benchmark_manifest):
        if not path.exists():
            raise SystemExit(f"Missing required manifest: {path}")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    metric = suite.get("selection_metric", "steer_macro_f1")
    latency_runs = int(suite.get("latency_runs", 50))
    status_path = output_dir / "suite_status.json"
    all_records: list[dict[str, Any]] = []
    winners: dict[str, dict[str, Any]] = {}
    total_runs = sum(len(stage["experiments"]) for stage in suite["stages"])
    total_runs += len(suite["confirmation"]["seeds"])
    run_number = 0

    for stage in suite["stages"]:
        stage_name = stage["name"]
        parent_name = stage.get("inherit_best")
        parent_config = winners[parent_name]["config"] if parent_name else base_config
        stage_records = []
        for experiment in stage["experiments"]:
            run_number += 1
            resolved = deep_merge(parent_config, experiment.get("overrides", {}))
            record = run_experiment(
                stage=stage_name,
                experiment_id=experiment["id"],
                description=experiment.get("description", ""),
                config=resolved,
                run_dir=output_dir / stage_name / experiment["id"],
                train_manifest=train_manifest,
                val_manifest=val_manifest,
                latency_runs=latency_runs,
                env=env,
                status_path=status_path,
                dry_run=args.dry_run,
                run_number=run_number,
                total_runs=total_runs,
            )
            stage_records.append(record)
            all_records.append(record)
            if not args.dry_run:
                write_leaderboard(output_dir, all_records, metric)
        if args.dry_run:
            winners[stage_name] = stage_records[0]
        else:
            winner = max(stage_records, key=lambda item: ranking_key(item, metric))
            winners[stage_name] = winner
            write_json(output_dir / stage_name / "winner.json", {
                "experiment": winner["experiment"],
                "run_dir": winner["run_dir"],
                "selection_metric": metric,
                "value": winner["val"][metric],
            })
            print(f"Stage {stage_name} winner: {winner['experiment']} ({metric}={winner['val'][metric]:.4f})")

    confirmation = suite["confirmation"]
    parent = winners[confirmation["inherit_best"]]
    confirmation_records = []
    for seed in confirmation["seeds"]:
        run_number += 1
        config = copy.deepcopy(parent["config"])
        config["seed"] = int(seed)
        config["train"]["epochs"] = int(confirmation["epochs"])
        config["train"]["early_stopping_patience"] = int(confirmation["early_stopping_patience"])
        record = run_experiment(
            stage="confirmation",
            experiment_id=f"seed_{seed}",
            description=f"Final unchanged recipe, random seed {seed}.",
            config=config,
            run_dir=output_dir / "confirmation" / f"seed_{seed}",
            train_manifest=train_manifest,
            val_manifest=val_manifest,
            latency_runs=latency_runs,
            env=env,
            status_path=status_path,
            dry_run=args.dry_run,
            run_number=run_number,
            total_runs=total_runs,
        )
        confirmation_records.append(record)
        all_records.append(record)
        if not args.dry_run:
            write_leaderboard(output_dir, all_records, metric)

    if args.dry_run:
        print(f"Dry run complete: {len(all_records)} planned training runs; no training was started.")
        return

    for record in confirmation_records:
        run_dir = Path(record["run_dir"])
        benchmark_output = run_dir / "benchmark_metrics.json"
        if not benchmark_output.exists():
            command = [
                sys.executable,
                "scripts/evaluate_model.py",
                "--checkpoint",
                str(run_dir / "best.pt"),
                "--manifest",
                str(benchmark_manifest),
                "--config",
                str(run_dir / "resolved_config.yaml"),
                "--output",
                str(benchmark_output),
            ]
            run_logged(command, log_path=run_dir / "benchmark_evaluation.log", env=env)
        record["benchmark"] = read_json(benchmark_output)

    macro_scores = [record["benchmark"]["steer_macro_f1"] for record in confirmation_records]
    brake_scores = [record["benchmark"]["pedal_f1"]["brake"] for record in confirmation_records]
    final_summary = {
        "selected_recipe_from": parent["run_dir"],
        "confirmation_seeds": confirmation["seeds"],
        "benchmark_note": "Previously inspected v2 test split; not a clean release holdout.",
        "benchmark_steer_macro_f1_mean": statistics.mean(macro_scores),
        "benchmark_steer_macro_f1_std": statistics.pstdev(macro_scores),
        "benchmark_brake_f1_mean": statistics.mean(brake_scores),
        "benchmark_brake_f1_std": statistics.pstdev(brake_scores),
        "beats_repeat_in_every_seed": all(
            record["benchmark"]["macro_f1_gain_over_repeat"] > 0 for record in confirmation_records
        ),
        "runs": [
            {
                "seed": record["config"]["seed"],
                "run_dir": record["run_dir"],
                "benchmark": record["benchmark"],
            }
            for record in confirmation_records
        ],
    }
    write_json(output_dir / "final_summary.json", final_summary)
    write_json(status_path, {"status": "complete", "final_summary": str(output_dir / "final_summary.json")})
    print(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
