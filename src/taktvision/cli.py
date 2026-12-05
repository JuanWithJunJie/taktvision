"""Unified CLI entrypoint (`taktvision`) for serving, training, reporting, and diagnostics."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from taktvision.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="taktvision",
        description="TaktVision: Real-time AI SOP compliance, Takt Time analytics, and Web control room.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml (default: ./config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch the FastAPI Web control-room dashboard")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--demo", action="store_true", help="Auto-start built-in synthetic workstation demo")

    p_ext = sub.add_parser("extract", help="Extract 252-dim hand kinematics features from videos")
    p_ext.add_argument("--video", type=Path, default=None, help="Single video file path")
    p_ext.add_argument("--video-dir", type=Path, default=None, help="Directory of training videos")

    p_train = sub.add_parser("train", help="Train the Dilated Residual 1D-TCN action model")
    p_train.add_argument("--epochs", type=int, default=60)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--val-video", type=str, default=None)

    sub.add_parser("export-onnx", help="Export trained PyTorch ActionTCN checkpoint to ONNX")

    p_ingest = sub.add_parser("ingest", help="Merge captured hard-negative samples into training data")
    p_ingest.add_argument("--clean", action="store_true", help="Clear pending folder after ingestion")

    p_rep = sub.add_parser("report", help="Generate standalone offline HTML+SVG production report")
    p_rep.add_argument("--run-dir", type=Path, default=None, help="Specific run folder to report on")
    p_rep.add_argument("--output", type=Path, default=Path("production_report.html"))

    p_diag = sub.add_parser("diagnose", help="Run xAI Grok (or offline Lean) bottleneck diagnosis on runs")
    p_diag.add_argument("--run-dir", type=Path, default=None, help="Specific run folder to diagnose")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base_dir = Path.cwd().resolve()
    cfg = load_config(args.config)

    if args.command == "serve":
        import uvicorn

        from taktvision.web.server import create_app

        app = create_app(config_path=args.config, base_dir=base_dir, auto_start_demo=args.demo)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "extract":
        from taktvision.modeling.trainer import extract_features_from_videos

        saved = extract_features_from_videos(cfg, base_dir, video_path=args.video, video_dir=args.video_dir)
        print(f"Extracted kinematics for {len(saved)} video(s).")
        return 0

    if args.command == "train":
        from taktvision.modeling.trainer import train_tcn_model

        meta = train_tcn_model(
            cfg, base_dir, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, val_video=args.val_video
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    if args.command == "export-onnx":
        from taktvision.modeling.trainer import export_model_onnx

        out = export_model_onnx(cfg, base_dir)
        print(f"Exported ONNX model to: {out}")
        return 0

    if args.command == "ingest":
        from taktvision.modeling.trainer import ingest_pending_samples

        copied, added = ingest_pending_samples(cfg, base_dir, clean=args.clean)
        print(f"Ingested {copied} feature window(s), added {added} timeline row(s).")
        return 0

    if args.command == "report":
        from taktvision.integrations.report import generate_production_report

        runs_dir = cfg.resolve_path(cfg.paths.runs_dir, base_dir)
        stats = generate_production_report(runs_dir, args.output, single_run_dir=args.run_dir)
        print(f"Report saved to {args.output} | Cycles: {len(stats['cycle_times'])} | Avg CT: {stats['avg_ct']}s")
        return 0

    if args.command == "diagnose":
        from taktvision.integrations.grok_advisor import GrokLineAdvisor
        from taktvision.integrations.report import aggregate_runs, load_run_records

        runs_dir = cfg.resolve_path(cfg.paths.runs_dir, base_dir)
        records = load_run_records(runs_dir, single_run_dir=args.run_dir)
        stats = aggregate_runs(records)
        summary = {
            "station": cfg.station.model_dump(),
            "completed_cycles": len(stats["cycle_times"]),
            "takt_target_sec": stats["takt_target"],
            "avg_ct_sec": stats["avg_ct"],
            "takt_adherence_pct": stats["takt_adherence_pct"],
            "pass_rate_pct": stats["pass_rate_pct"],
            "slow_steps": stats["slow_steps"],
            "timeout_steps": stats["timeout_steps"],
            "step_breakdown": [
                {
                    "code": s["label"],
                    "label": s["label"],
                    "display_name": s["name"],
                    "avg_duration_sec": s["avg_sec"],
                    "timeout_count": s["timeouts"],
                }
                for s in stats["steps"]
            ],
        }
        events = [e for r in records for e in r["data"].get("events", [])][-20:]
        report = GrokLineAdvisor(cfg.grok).diagnose(summary, events)
        print(f"[{report.provider} / {report.model}] {report.headline}\n")
        print(report.analysis_markdown)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
