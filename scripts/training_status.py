#!/usr/bin/env python3
"""Show current process and latest persisted metrics for a training run."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path, default=Path("artifacts/sanity-v0"))
    parser.add_argument("--compact", action="store_true", help="print only current epoch, total progress and ETA")
    args = parser.parse_args()
    processes = subprocess.run(["pgrep", "-fl", "wd2_controller.train"], text=True, capture_output=True).stdout.strip()
    is_running = bool(processes)
    progress_path = args.run / "progress.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))

        def readable(seconds: float | None) -> str:
            if seconds is None:
                return "estimating"
            seconds = max(0, int(seconds))
            return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"

        status = progress.get("status")
        if not is_running and status in {"training", "validating"}:
            status = "interrupted_or_stale"
        if args.compact:
            eta = readable(progress.get("eta_seconds"))
            if status == "validating":
                eta = "po_validaci"
            print(
                f"stav={status} | "
                f"epocha={progress.get('epoch')}/{progress.get('total_epochs')} | "
                f"celkem={progress.get('percent', 0):.1f}% | "
                f"uplynulo={readable(progress.get('elapsed_seconds'))} | "
                f"ETA={eta}"
            )
            return
        print("trainer_process=" + (processes or "not_running"))
        print(f"run={args.run}")
        print(
            "progress="
            f"status={status} "
            f"epoch={progress.get('epoch')}/{progress.get('total_epochs')} "
            f"batch={progress.get('batch')}/{progress.get('batches_in_epoch')} "
            f"done={progress.get('percent', 0):.1f}% "
            f"elapsed={readable(progress.get('elapsed_seconds'))} "
            f"eta={readable(progress.get('eta_seconds'))}"
        )
    if args.compact:
        print("stav=čeká_na_první_batch | epocha=— | celkem=0.0% | ETA=estimating")
        return
    print("trainer_process=" + (processes or "not_running"))
    print(f"run={args.run}")
    metrics_path = args.run / "metrics.json"
    if not metrics_path.exists():
        print("metrics=not_written_yet")
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not metrics:
        print("metrics=empty")
        return
    latest = metrics[-1]
    best_macro = max(metrics, key=lambda item: item.get("steer_macro_f1", -1.0))
    best_loss = min(metrics, key=lambda item: item.get("val_loss", float("inf")))
    print("latest=" + json.dumps(latest, sort_keys=True))
    print("best_macro_f1=" + json.dumps(best_macro, sort_keys=True))
    print("best_val_loss=" + json.dumps(best_loss, sort_keys=True))
    for name in ("best.pt", "best_macro_f1.pt", "best_val_loss.pt"):
        path = args.run / name
        print(f"{name}={'ready' if path.exists() else 'missing'}")


if __name__ == "__main__":
    main()
