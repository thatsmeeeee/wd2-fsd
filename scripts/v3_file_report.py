#!/usr/bin/env python3
"""Write a self-refreshing file:// progress report without a web server."""

from __future__ import annotations

import html
import json
import csv
import subprocess
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = ROOT / "artifacts/experiments/v3-systematic"
REPORT = RUN_ROOT / "live_report.html"


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def duration(seconds: object) -> str:
    try:
        seconds = max(0, round(float(seconds)))
    except (TypeError, ValueError):
        return "—"
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min {seconds:02d} s"


def tail(path: Path, lines: int = 18) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "Čekám na výstup traineru…"


def process_status() -> str:
    try:
        pid = subprocess.run(["/usr/bin/pgrep", "-f", "wd2_controller.train"], text=True, capture_output=True).stdout.splitlines()[0]
        values = subprocess.run(["/bin/ps", "-p", pid, "-o", "%cpu=,rss=,etime="], text=True, capture_output=True).stdout.split()
        return f"PID {pid} · CPU {float(values[0]):.1f} % · RAM {int(values[1]) / 1024:.0f} MB · proces {values[2]}"
    except (IndexError, ValueError):
        return "Proces traineru se právě nezjistil"


def leaderboard() -> list[dict[str, str]]:
    try:
        with (RUN_ROOT / "leaderboard.csv").open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def stage_map(active: str, leaders: list[dict[str, str]]) -> tuple[str, int]:
    suite = yaml.safe_load((ROOT / "configs/experiments/v3_suite.yaml").read_text(encoding="utf-8"))
    stages = [(item["name"], len(item["experiments"])) for item in suite["stages"]]
    stages.append(("confirmation", len(suite["confirmation"]["seeds"])))
    done = {name: 0 for name, _ in stages}
    for row in leaders:
        if row.get("stage") in done:
            done[row["stage"]] += 1
    cards = "".join(
        f"<div class='stage {'active' if name == active else 'complete' if done[name] == total else ''}'>"
        f"<span>{html.escape(name)}</span><strong>{done[name]}/{total}</strong><div class='mini'><i style='width:{done[name] / total * 100:.0f}%'></i></div></div>"
        for name, total in stages
    )
    return cards, sum(total for _, total in stages)


def total_eta(progress: dict, run_number: object) -> str:
    finished = [item.get("elapsed_seconds", 0) for path in RUN_ROOT.glob("*/*/progress.json")
                if (item := read_json(path)).get("status") == "complete"]
    average = sum(finished) / len(finished) if finished else 0
    try:
        remaining = 17 - int(run_number)
    except (TypeError, ValueError):
        remaining = 0
    return duration(float(progress.get("eta_seconds", 0)) + average * remaining)


def render() -> str:
    suite = read_json(RUN_ROOT / "suite_status.json")
    run_dir = Path(suite.get("run_dir", ""))
    progress = read_json(run_dir / "progress.json") if run_dir else {}
    percent = float(progress.get("percent", 0))
    stage = html.escape(str(suite.get("stage", "čekám")))
    experiment = html.escape(str(suite.get("experiment", "čekám")))
    number = suite.get("run_number", "—")
    epoch = progress.get("epoch", "—")
    total_epochs = progress.get("total_epochs", "—")
    batch = progress.get("batch", "—")
    batches = progress.get("batches_in_epoch", "—")
    metrics = read_json(run_dir / "metrics.json") if run_dir else []
    latest = metrics[-1] if isinstance(metrics, list) and metrics else {}
    leaders = leaderboard()
    stage_cards, total_runs = stage_map(str(suite.get("stage", "")), leaders)
    overall = ((int(number) - 1 + percent / 100) / total_runs * 100) if str(number).isdigit() else 0
    rows = "".join(
        f"<tr><td>{html.escape(row.get('stage', ''))}/{html.escape(row.get('experiment', ''))}</td>"
        f"<td>{html.escape(row.get('val_macro_f1', '—'))}</td><td>{html.escape(row.get('transition_f1', '—'))}</td>"
        f"<td>{html.escape(row.get('p95_ms', '—'))} ms</td></tr>"
        for row in leaders[:8]
    ) or "<tr><td colspan='4'>Zatím nejsou dokončené experimenty.</td></tr>"
    now = time.strftime("%H:%M:%S")
    return f'''<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="4">
<title>WD2 live report</title><style>
body{{margin:0;background:#080a0d;color:#f3f6f8;font:16px -apple-system,BlinkMacSystemFont,sans-serif;padding:38px}}main{{max-width:1180px;margin:auto}}.card{{background:#15191f;border:1px solid #27313c;border-radius:18px;padding:24px;margin:16px 0}}h1{{margin:0 0 6px}}h2{{font-size:16px;margin:0 0 16px}}.muted{{color:#9aa8b5}}.value{{font-size:42px;margin:18px 0 8px}}.bar{{height:14px;background:#29313a;border-radius:20px;overflow:hidden}}.bar i{{display:block;height:100%;width:{percent:.2f}%;background:linear-gradient(90deg,#69d8ff,#63edae)}}.overall i{{width:{overall:.2f}%}}.grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}strong{{display:block;font-size:24px;margin-top:5px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border-top:1px solid #27313c;text-align:left}}th{{color:#9aa8b5;font-size:12px}}pre{{margin:0;max-height:280px;overflow:auto;white-space:pre-wrap;color:#b7c3ce;font:12px/1.55 ui-monospace,monospace}}.stages{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}.stage{{padding:14px;border:1px solid #27313c;border-radius:12px;color:#9aa8b5}}.stage.active{{border-color:#69d8ff;color:#f3f6f8}}.stage.complete{{border-color:#63edae}}.stage strong{{font-size:20px}}.mini{{height:5px;background:#29313a;border-radius:8px;margin-top:10px;overflow:hidden}}.mini i{{display:block;height:100%;background:#63edae}}@media(max-width:700px){{body{{padding:18px}}.grid,.stages{{grid-template-columns:1fr}}}}</style>
<main><p class="muted">WD2 · lokální souborový report · obnovení každé 4 s</p><h1>{experiment}</h1><p class="muted">Fáze: {stage} · experiment {number}/{total_runs}</p>
<section class="card"><div class="value">{percent:.1f} %</div><div class="bar"><i></i></div><p class="muted">epocha {epoch}/{total_epochs} · batch {batch}/{batches}</p></section>
<section class="card overall"><h2>Celý experimentální plán · {overall:.1f} %</h2><div class="bar"><i></i></div><p class="muted">Hotovo {int(number) - 1 if str(number).isdigit() else 0} běhů · právě běží {number}. z {total_runs} · odhad do úplného konce: <b>{total_eta(progress, number)}</b></p></section>
<section class="card"><h2>Mapa experimentů</h2><div class="stages">{stage_cards}</div></section>
<section class="grid"><div class="card"><span class="muted">Odhad do konce běhu</span><strong>{duration(progress.get("eta_seconds"))}</strong></div><div class="card"><span class="muted">Uplynulo</span><strong>{duration(progress.get("elapsed_seconds"))}</strong></div><div class="card"><span class="muted">Trainer</span><strong style="font-size:16px">{process_status()}</strong></div><div class="card"><span class="muted">Poslední validace</span><strong style="font-size:16px">Macro F1 {html.escape(str(latest.get("steer_macro_f1", "čekám na epochu")))}</strong><p class="muted">Val loss {html.escape(str(latest.get("val_loss", "—")))}</p></div></section>
<section class="card"><h2>Leaderboard</h2><table><tr><th>Experiment</th><th>Macro F1</th><th>Transition</th><th>p95</th></tr>{rows}</table></section>
<section class="card"><h2>Živý log</h2><pre>{html.escape(tail(run_dir / "train.log") if run_dir else "Čekám na běh…")}</pre></section><p class="muted">Aktualizováno {now}</p></main>'''


while True:
    output = REPORT.with_suffix(".tmp")
    output.write_text(render(), encoding="utf-8")
    output.replace(REPORT)
    time.sleep(2)
