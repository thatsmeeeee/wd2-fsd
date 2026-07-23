#!/usr/bin/env python3
"""Self-refreshing file report for one fine-tune run."""

import json
import sys
import time
import datetime
from pathlib import Path

run = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path("artifacts/experiments/v3-timegrid-finetune/ft_control")
)
report = run / "live_report.html"
history_path = run / "eta_history.json"
baseline_path = run / "eta_baseline.json"


def load(p, default):
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return default


while True:
    p = load(run / "progress.json", {})
    metrics = load(run / "metrics.json", [])
    last = metrics[-1] if metrics else {}
    pct = float(p.get("percent", 0))
    eta = float(p.get("eta_seconds", 0))
    h, m = divmod(round(eta) // 60, 60)
    now = time.time()
    hist = load(history_path, [])
    if not hist or now - hist[-1]["t"] >= 15:
        hist = (hist + [{"t": now, "eta": eta}])[-120:]
        history_path.write_text(json.dumps(hist))
    finish = datetime.datetime.fromtimestamp(now + eta).strftime("%H:%M") if eta else "—"
    default_start = datetime.datetime.combine(
        datetime.date.today(), datetime.time(9, 26)
    ).timestamp()
    default_finish = datetime.datetime.combine(
        datetime.date.today(), datetime.time(14, 5)
    ).timestamp()
    baseline_data = load(baseline_path, {"started": default_start, "finish": default_finish})
    if not baseline_path.exists():
        baseline_path.write_text(json.dumps(baseline_data))
    baseline_finish = baseline_data["finish"]
    delta = (now + eta) - baseline_finish
    pace = "Rychleji" if delta < -60 else "Pomaleji" if delta > 60 else "Podle plánu"
    pace_detail = (
        f"{abs(round(delta / 60))} min proti původní ETA"
        if abs(delta) >= 60
        else "odhad je stabilní"
    )
    finishes = [x["t"] + x["eta"] for x in hist] or [baseline_finish]
    lower = min(baseline_finish, *finishes) - 900
    upper = max(baseline_finish, *finishes) + 900
    points = " ".join(
        f"{(x['t'] - baseline_data['started']) / max(1, now - baseline_data['started']) * 100:.1f},{90 - (x['t'] + x['eta'] - lower) / (upper - lower) * 80:.1f}"
        for x in hist
    )
    score = f"{float(last['steer_macro_f1']):.4f}" if "steer_macro_f1" in last else "—"
    text = f"""<!doctype html><meta charset=utf-8><style>
body{{margin:0;background:#0b0f14;color:#eef4f8;font:15px -apple-system;padding:32px}}main{{max-width:1000px;margin:auto}}h1{{margin:0;font-size:28px}}.sub{{color:#91a1af;margin:7px 0 25px}}.grid{{display:grid;grid-template-columns:1.6fr 1fr 1fr;gap:14px}}.card{{background:#151c24;border:1px solid #25313e;border-radius:16px;padding:18px}}.label{{font-size:12px;text-transform:uppercase;color:#91a1af;letter-spacing:.08em}}.big{{font-size:42px;font-weight:700;margin:7px 0}}.value{{font-size:26px;font-weight:650;margin:8px 0}}.bar{{height:11px;background:#293542;border-radius:9px;overflow:hidden;margin:14px 0}}i{{display:block;height:100%;width:{pct}%;background:linear-gradient(90deg,#57d7aa,#72b8ff);border-radius:9px}}.ok{{color:#63dca4}}.warn{{color:#f2c66d}}svg{{width:100%;height:115px}}polyline{{fill:none;stroke:#72b8ff;stroke-width:2}}.wide{{grid-column:span 3}}.meta{{color:#91a1af;margin:4px 0}}@media(max-width:750px){{body{{padding:18px}}.grid{{grid-template-columns:1fr}}.wide{{grid-column:span 1}}}}</style><main>
<h1>FT-control</h1><p class=sub>Timegrid 7.5 Hz · parent v3 · low-LR fine-tune</p>
<section class=grid><div class="card wide"><div class=label>Progress</div><div class=big>{pct:.1f}%</div><div class=bar><i></i></div><div class=meta>Epoch {p.get("epoch", "—")} / {p.get("total_epochs", "—")} &nbsp;·&nbsp; Batch {p.get("batch", "—")} / {p.get("batches_in_epoch", "—")}</div></div>
<div class=card><div class=label>Estimated finish</div><div class=value>{finish}</div><div class=meta>{h} h {m:02d} min remaining</div></div><div class=card><div class=label>Pace</div><div class="value {"ok" if delta <= 60 else "warn"}">{pace}</div><div class=meta>{pace_detail}</div></div><div class=card><div class=label>Latest validation</div><div class=value>{score}</div><div class=meta>H_expert Macro-F1</div></div>
<div class="card wide"><div class=label>Odhad dokončení v čase</div><div class=meta>osa X: od startu 09:26 · osa Y: čas dokončení · původní odhad: 14:05</div><svg viewBox='0 0 100 100' preserveAspectRatio='none'><polyline points='0,{90 - (baseline_finish - lower) / (upper - lower) * 80:.1f} 100,{90 - (baseline_finish - lower) / (upper - lower) * 80:.1f}' style='stroke:#596776;stroke-dasharray:3 3'/><polyline points='{points}'/></svg></div></section></main><script>setTimeout(()=>location.replace(location.pathname+'?t='+Date.now()),3000)</script>"""
    tmp = report.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(report)
    time.sleep(2)
