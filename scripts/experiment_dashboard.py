#!/usr/bin/env python3
"""Read-only localhost dashboard for a staged WD2 experiment suite."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml


ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "dashboard" / "index.html"


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return default


def tail(path: Path, lines: int = 35) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            position = handle.tell()
            block = bytearray()
            while position > 0 and block.count(b"\n") <= lines:
                size = min(4096, position)
                position -= size
                handle.seek(position)
                block[:0] = handle.read(size)
        return b"\n".join(block.splitlines()[-lines:]).decode("utf-8", errors="replace")
    except OSError:
        return ""


def process_status() -> dict[str, Any]:
    output = subprocess.run(
        ["pgrep", "-f", "wd2_controller.train"], text=True, capture_output=True
    ).stdout.splitlines()
    if not output:
        return {"running": False}
    pid = output[0].strip()
    details = subprocess.run(
        ["ps", "-p", pid, "-o", "pid=,%cpu=,rss=,etime="],
        text=True,
        capture_output=True,
    ).stdout.strip().split()
    if len(details) < 4:
        return {"running": True, "pid": pid}
    return {
        "running": True,
        "pid": details[0],
        "cpu_percent": float(details[1]),
        "memory_mb": int(details[2]) / 1024,
        "elapsed": details[3],
    }


class DashboardState:
    def __init__(self, run_root: Path, suite_path: Path) -> None:
        self.run_root = run_root.resolve()
        self.suite_path = suite_path.resolve()
        self.suite = yaml.safe_load(self.suite_path.read_text(encoding="utf-8"))
        self.stage_sizes = {
            stage["name"]: len(stage["experiments"]) for stage in self.suite["stages"]
        }
        self.stage_sizes["confirmation"] = len(self.suite["confirmation"]["seeds"])
        self.total_runs = sum(self.stage_sizes.values())
        self._snapshot_lock = threading.Lock()
        self._cached_snapshot = self._empty_snapshot()

    def _empty_snapshot(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite.get("name"),
            "root": str(self.run_root),
            "suite_status": {},
            "process": {"running": False},
            "device": None,
            "current": {},
            "current_metrics": [],
            "leaderboard": [],
            "stages": [
                {"name": name, "total": total, "completed": 0, "active": False}
                for name, total in self.stage_sizes.items()
            ],
            "completed": 0,
            "total_runs": self.total_runs,
            "overall_percent": 0,
            "overall_eta_seconds": None,
            "log_tail": "Načítám stav experimentu…",
            "server_time": time.time(),
        }

    def refresh_cache(self) -> None:
        snapshot = self.snapshot()
        with self._snapshot_lock:
            self._cached_snapshot = snapshot

    def cached_snapshot(self) -> dict[str, Any]:
        with self._snapshot_lock:
            return self._cached_snapshot

    def start_cache_refresh(self) -> None:
        def refresh_loop() -> None:
            while True:
                try:
                    self.refresh_cache()
                except Exception:
                    pass
                time.sleep(2)

        threading.Thread(target=refresh_loop, daemon=True).start()

    def leaderboard(self) -> list[dict[str, Any]]:
        path = self.run_root / "leaderboard.csv"
        try:
            with path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        except OSError:
            return []
        numeric = {
            "val_macro_f1", "gain_over_repeat", "transition_f1",
            "false_turn_rate", "brake_f1", "p95_ms",
        }
        for row in rows:
            for key in numeric:
                try:
                    row[key] = float(row[key])
                except (ValueError, TypeError):
                    row[key] = None
        return rows

    def snapshot(self) -> dict[str, Any]:
        status = read_json(self.run_root / "suite_status.json", {})
        current_dir = Path(status["run_dir"]) if status.get("run_dir") else None
        progress = read_json(current_dir / "progress.json", {}) if current_dir else {}
        metrics = read_json(current_dir / "metrics.json", []) if current_dir else []
        leaders = self.leaderboard()
        completed_by_stage = {name: 0 for name in self.stage_sizes}
        for row in leaders:
            if row.get("stage") in completed_by_stage:
                completed_by_stage[row["stage"]] += 1
        completed = len(leaders)
        current_fraction = 0.0
        if progress and progress.get("status") != "complete":
            current_fraction = float(progress.get("percent", 0)) / 100
        overall_percent = 100 * min(completed + current_fraction, self.total_runs) / self.total_runs

        elapsed_total = 0.0
        for progress_path in self.run_root.glob("*/*/progress.json"):
            item = read_json(progress_path, {})
            elapsed_total += float(item.get("elapsed_seconds", 0))
        work_done = max(completed + current_fraction, 0.001)
        overall_eta = elapsed_total / work_done * max(self.total_runs - work_done, 0)
        log_path = current_dir / "train.log" if current_dir else Path("/missing")
        device = None
        log_tail = tail(log_path)
        if '"device": "mps"' in log_tail:
            device = "mps"
        elif '"device": "cpu"' in log_tail:
            device = "cpu"
        if device is None and process_status().get("running"):
            device = "mps"  # configs use auto and this machine has already verified MPS

        stages = []
        current_stage = status.get("stage")
        for name, total in self.stage_sizes.items():
            stages.append({
                "name": name,
                "total": total,
                "completed": completed_by_stage[name],
                "active": name == current_stage,
            })
        current = {
            "stage": status.get("stage"),
            "experiment": status.get("experiment"),
            "run_dir": status.get("run_dir"),
            "run_number": status.get("run_number"),
            "status": progress.get("status", status.get("status")),
            "percent": progress.get("percent", 100 if status.get("status") == "complete" else 0),
            "epoch": progress.get("epoch"),
            "total_epochs": progress.get("total_epochs"),
            "batch": progress.get("batch"),
            "batches_in_epoch": progress.get("batches_in_epoch"),
            "eta_seconds": progress.get("eta_seconds"),
            "elapsed_seconds": progress.get("elapsed_seconds"),
        }
        process = process_status()
        return {
            "suite_name": self.suite.get("name"),
            "root": str(self.run_root),
            "suite_status": status,
            "process": process,
            "device": device,
            "current": current,
            "current_metrics": metrics,
            "leaderboard": leaders,
            "stages": stages,
            "completed": completed,
            "total_runs": self.total_runs,
            "overall_percent": overall_percent,
            "overall_eta_seconds": overall_eta,
            "log_tail": log_tail,
            "server_time": time.time(),
        }


def make_handler(state: DashboardState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/status":
                try:
                    body = json.dumps(state.cached_snapshot()).encode()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                except Exception as error:  # dashboard must expose read failures, not die
                    body = json.dumps({"error": str(error)}).encode()
                    self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
            elif path in {"/", "/index.html"}:
                body = INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
            else:
                body = b"not found"
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("artifacts/experiments/v3-systematic"))
    parser.add_argument("--suite", type=Path, default=Path("configs/experiments/v3_suite.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    run_root = args.run if args.run.is_absolute() else ROOT / args.run
    suite_path = args.suite if args.suite.is_absolute() else ROOT / args.suite
    state = DashboardState(run_root, suite_path)
    state.start_cache_refresh()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}"
    print(f"WD2 dashboard: {url}")
    print("Stop dashboard with Ctrl-C. Training continues independently.")
    if not args.no_open:
        threading.Timer(
            0.4,
            lambda: subprocess.Popen(
                ["open", "-a", "Safari", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            ),
        ).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
