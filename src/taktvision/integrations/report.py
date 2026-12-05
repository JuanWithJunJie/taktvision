"""Standalone offline HTML + SVG production & multi-station Takt Time report generator."""

from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def load_run_records(runs_dir: Path, single_run_dir: Path | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if single_run_dir is not None:
        rj = single_run_dir / "result.json"
        if rj.exists():
            records.append({"name": single_run_dir.name, "data": json.loads(rj.read_text(encoding="utf-8"))})
        return records

    if not runs_dir.exists():
        return records
    for rd in sorted(runs_dir.glob("*/")):
        rj = rd / "result.json"
        if rj.exists():
            try:
                records.append({"name": rd.name, "data": json.loads(rj.read_text(encoding="utf-8"))})
            except Exception:
                continue
    return records


def aggregate_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    cycle_times: list[float] = []
    takt_targets: list[float] = []
    step_order: list[str] = []
    step_names: dict[str, str] = {}
    step_durs: dict[str, list[float]] = {}
    step_timeouts: dict[str, int] = {}
    pass_steps = 0
    slow_steps = 0
    timeout_steps = 0
    on_takt = 0

    for rec in records:
        data = rec["data"]
        summary = data.get("summary", {})
        station = summary.get("station", data.get("station", {}))
        takt = float(station.get("takt_target_sec", summary.get("takt_target_sec", 12.0)))
        takt_targets.append(takt)

        for ct in summary.get("cycle_times_sec", data.get("cycle_times_sec", [])):
            ct_f = float(ct)
            cycle_times.append(ct_f)
            if ct_f <= takt:
                on_takt += 1

        for sb in summary.get("step_breakdown", []):
            lbl = sb["label"]
            if lbl not in step_durs:
                step_order.append(lbl)
                step_names[lbl] = f"{sb.get('code', '')} {sb.get('display_name', lbl)}".strip()
                step_durs[lbl] = []
                step_timeouts[lbl] = 0

        for ev in data.get("events", []):
            kind = ev.get("kind")
            lbl = ev.get("step_label", "")
            if kind == "step_completed":
                pass_steps += 1
                if ev.get("quality") == "slow":
                    slow_steps += 1
                if lbl not in step_durs:
                    step_order.append(lbl)
                    step_names[lbl] = f"{ev.get('step_code', '')} {ev.get('step_name', lbl)}".strip()
                    step_durs[lbl] = []
                    step_timeouts[lbl] = 0
                step_durs[lbl].append(float(ev.get("duration_sec", 0.0)))
            elif kind == "step_timeout":
                timeout_steps += 1
                if lbl not in step_durs:
                    step_order.append(lbl)
                    step_names[lbl] = f"{ev.get('step_code', '')} {ev.get('step_name', lbl)}".strip()
                    step_durs[lbl] = []
                    step_timeouts[lbl] = 0
                step_timeouts[lbl] = step_timeouts.get(lbl, 0) + 1

    total_steps = pass_steps + timeout_steps
    avg_ct = round(sum(cycle_times) / len(cycle_times), 3) if cycle_times else None
    takt_ref = round(sum(takt_targets) / len(takt_targets), 2) if takt_targets else 12.0
    takt_rate = round(on_takt / len(cycle_times) * 100.0, 1) if cycle_times else 100.0
    pass_rate = round(pass_steps / total_steps * 100.0, 1) if total_steps else 100.0

    steps_agg = [
        {
            "label": lbl,
            "name": step_names.get(lbl, lbl),
            "avg_sec": round(sum(step_durs[lbl]) / len(step_durs[lbl]), 3) if step_durs[lbl] else 0.0,
            "completed": len(step_durs[lbl]),
            "timeouts": step_timeouts.get(lbl, 0),
        }
        for lbl in step_order
    ]

    return {
        "run_count": len(records),
        "cycle_times": cycle_times,
        "avg_ct": avg_ct,
        "takt_target": takt_ref,
        "takt_adherence_pct": takt_rate,
        "pass_steps": pass_steps,
        "slow_steps": slow_steps,
        "timeout_steps": timeout_steps,
        "pass_rate_pct": pass_rate,
        "steps": steps_agg,
    }


def aggregate_by_station(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        summary = rec["data"].get("summary", {})
        st = summary.get("station", {}).get("station", "Unknown Station")
        grouped.setdefault(st, []).append(rec)
    return {st: aggregate_runs(items) for st, items in grouped.items()}


def _svg_ct_chart(cycle_times: list[float], takt_target: float, width: int = 860, height: int = 230) -> str:
    if not cycle_times:
        return '<p class="muted">No completed cycles recorded yet.</p>'
    pad_l, pad_r, pad_t, pad_b = 52, 24, 20, 34
    vmax = max(max(cycle_times), takt_target) * 1.18 or 1.0
    vmin = 0.0
    span = max(vmax - vmin, 1e-6)
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def y_of(val: float) -> float:
        return pad_t + (vmax - val) / span * plot_h

    grid = []
    for i in range(5):
        val = vmax * (1.0 - i / 4.0)
        gy = y_of(val)
        grid.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" stroke="#1f2d3d" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" fill="#7f93aa" font-size="11" text-anchor="end">{val:.1f}s</text>')

    ty = y_of(takt_target)
    takt_line = (
        f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
        f'stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="6,4"/>'
        f'<text x="{width - pad_r}" y="{ty - 6:.1f}" fill="#f59e0b" font-size="11" text-anchor="end">Takt {takt_target:.1f}s</text>'
    )

    n = len(cycle_times)
    pts = []
    dots = []
    xlabels = []
    for i, val in enumerate(cycle_times):
        x = pad_l + (plot_w / 2 if n == 1 else i * plot_w / (n - 1))
        y = y_of(val)
        pts.append(f"{x:.1f},{y:.1f}")
        color = "#22d3ee" if val <= takt_target else "#fb7185"
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        if n <= 20 or i % max(1, n // 12) == 0:
            xlabels.append(f'<text x="{x:.1f}" y="{height - 10}" fill="#7f93aa" font-size="11" text-anchor="middle">C{i + 1}</text>')

    poly = f'<polyline points="{" ".join(pts)}" fill="none" stroke="#22d3ee" stroke-width="2.5"/>' if n >= 2 else ""
    return f'<svg width="100%" viewBox="0 0 {width} {height}">{"".join(grid)}{takt_line}{poly}{"".join(dots)}{"".join(xlabels)}</svg>'


def _svg_bottleneck_chart(steps: list[dict[str, Any]], width: int = 860, height: int = 230) -> str:
    if not steps:
        return '<p class="muted">No step duration samples recorded yet.</p>'
    pad_l, pad_r, pad_t, pad_b = 52, 24, 24, 40
    vmax = max((s["avg_sec"] for s in steps), default=1.0) * 1.25 or 1.0
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    slot = plot_w / len(steps)
    bw = min(72.0, slot * 0.48)

    bars = []
    for idx, s in enumerate(steps):
        cx = pad_l + idx * slot + slot / 2
        bh = max(4.0, (s["avg_sec"] / vmax) * plot_h)
        by = pad_t + plot_h - bh
        color = "#fb7185" if s["timeouts"] > 0 else "#10b981"
        safe_name = html.escape(s["name"][:18])
        badge = f"Timeout x{s['timeouts']}" if s["timeouts"] > 0 else ""
        bars.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{color}"/>'
            f'<text x="{cx:.1f}" y="{by - 6:.1f}" fill="#e2ecf7" font-size="12" text-anchor="middle">{s["avg_sec"]:.2f}s</text>'
            f'<text x="{cx:.1f}" y="{by - 20:.1f}" fill="#fb7185" font-size="10" text-anchor="middle">{badge}</text>'
            f'<text x="{cx:.1f}" y="{height - 14}" fill="#94a9c0" font-size="11" text-anchor="middle">{safe_name}</text>'
        )
    return f'<svg width="100%" viewBox="0 0 {width} {height}">{"".join(bars)}</svg>'


def render_report_html(
    stats: dict[str, Any],
    records: list[dict[str, Any]],
    station_stats: dict[str, dict[str, Any]] | None = None,
) -> str:
    ct_svg = _svg_ct_chart(stats["cycle_times"], stats["takt_target"])
    bar_svg = _svg_bottleneck_chart(stats["steps"])
    avg_ct_txt = f"{stats['avg_ct']:.2f}s" if stats["avg_ct"] is not None else "--"

    station_rows = ""
    if station_stats:
        for st, s in station_stats.items():
            sct = f"{s['avg_ct']:.2f}s" if s["avg_ct"] is not None else "--"
            station_rows += (
                f"<tr><td>{html.escape(st)}</td><td>{len(s['cycle_times'])}</td>"
                f"<td>{sct}</td><td>{s['takt_adherence_pct']:.1f}%</td>"
                f"<td>{s['pass_rate_pct']:.1f}%</td><td>{s['timeout_steps']}</td></tr>"
            )

    run_list = "".join(
        f'<div class="run-row">• <strong>{html.escape(r["name"])}</strong> — '
        f'{html.escape(str(r["data"].get("source", "")))}</div>'
        for r in records
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>TaktVision Production Report</title>
<style>
  body {{ background:#0b111b; color:#dce7f5; font-family:Inter,system-ui,-apple-system,'Microsoft YaHei',sans-serif; margin:0; padding:28px; }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  h1 {{ color:#22d3ee; margin:0 0 6px; font-size:24px; letter-spacing:.5px; }}
  .sub {{ color:#7f93aa; font-size:13px; margin-bottom:22px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin-bottom:20px; }}
  .kpi {{ background:#111a28; border:1px solid #1e2d42; border-radius:12px; padding:16px 18px; }}
  .kpi .v {{ font-size:26px; font-weight:700; font-family:ui-monospace,Consolas,monospace; color:#22d3ee; }}
  .kpi .l {{ font-size:12px; color:#7f93aa; margin-top:4px; }}
  .panel {{ background:#111a28; border:1px solid #1e2d42; border-radius:12px; padding:18px 20px; margin-bottom:18px; }}
  .panel h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:1.4px; color:#22d3ee; margin:0 0 12px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid #1e2d42; text-align:center; }}
  th {{ color:#7f93aa; font-size:11px; text-transform:uppercase; }}
  .muted {{ color:#7f93aa; font-size:13px; }}
  .run-row {{ color:#94a9c0; font-size:13px; margin:4px 0; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>TaktVision · Production &amp; Takt Time Report</h1>
  <div class="sub">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Runs aggregated: {len(records)}</div>
  <div class="grid">
    <div class="kpi"><div class="v">{avg_ct_txt}</div><div class="l">Average CT (Target {stats['takt_target']:.1f}s)</div></div>
    <div class="kpi"><div class="v" style="color:#10b981">{stats['takt_adherence_pct']:.1f}%</div><div class="l">Takt Adherence ({len(stats['cycle_times'])} cycles)</div></div>
    <div class="kpi"><div class="v" style="color:#10b981">{stats['pass_rate_pct']:.1f}%</div><div class="l">SOP Step Pass Rate</div></div>
    <div class="kpi"><div class="v" style="color:#f59e0b">{stats['slow_steps']}</div><div class="l">Slow Step Alerts</div></div>
    <div class="kpi"><div class="v" style="color:#fb7185">{stats['timeout_steps']}</div><div class="l">Timeout Skips</div></div>
  </div>
  <div class="panel">
    <h2>Cycle Time Trend vs Takt Target</h2>
    {ct_svg}
  </div>
  <div class="panel">
    <h2>Step Bottleneck Analysis (Avg Duration &amp; Timeouts)</h2>
    {bar_svg}
  </div>
  {"<div class='panel'><h2>Multi-Station Comparison</h2><table><tr><th>Station</th><th>Cycles</th><th>Avg CT</th><th>Takt Adherence</th><th>Pass Rate</th><th>Timeouts</th></tr>" + station_rows + "</table></div>" if station_rows else ""}
  <div class="panel">
    <h2>Included Run Sessions</h2>
    {run_list or '<p class="muted">No saved run sessions found yet.</p>'}
  </div>
</div>
</body>
</html>"""


def generate_production_report(
    runs_dir: Path,
    output_path: Path,
    single_run_dir: Path | None = None,
) -> dict[str, Any]:
    records = load_run_records(runs_dir, single_run_dir=single_run_dir)
    stats = aggregate_runs(records)
    station_stats = aggregate_by_station(records)
    html_text = render_report_html(stats, records, station_stats)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return stats
