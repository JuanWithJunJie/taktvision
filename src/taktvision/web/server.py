"""FastAPI application serving REST API, MJPEG video feed, WebSocket telemetry, and Web UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from taktvision import __version__
from taktvision.config import AppConfig, load_config, save_config
from taktvision.engine.runner import PipelineRunner
from taktvision.integrations.grok_advisor import GrokLineAdvisor
from taktvision.integrations.report import aggregate_by_station, aggregate_runs, load_run_records, render_report_html


class StartRequest(BaseModel):
    source: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.01, le=1.0)


class ThresholdRequest(BaseModel):
    confidence_threshold: float = Field(..., ge=0.01, le=1.0)


class DiagnoseRequest(BaseModel):
    api_key: str | None = None


def create_app(
    config_path: Path | None = None,
    base_dir: Path | None = None,
    auto_start_demo: bool = False,
) -> FastAPI:
    resolved_base = (base_dir or Path.cwd()).resolve()
    resolved_cfg_path = config_path or (resolved_base / "config.yaml")
    cfg = load_config(resolved_cfg_path)
    runner = PipelineRunner(cfg, resolved_base)
    static_dir = Path(__file__).resolve().parent / "static"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_start_demo:
            runner.start(source="demo")
        yield
        runner.stop()

    app = FastAPI(
        title="TaktVision API",
        version=__version__,
        description="Real-time AI SOP compliance, Takt Time analytics, and industrial Web control room.",
        lifespan=lifespan,
    )
    app.state.runner = runner
    app.state.config_path = resolved_cfg_path
    app.state.base_dir = resolved_base

    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        idx = static_dir / "index.html"
        if not idx.exists():
            return HTMLResponse("<h1>TaktVision Dashboard assets missing.</h1>", status_code=500)
        return HTMLResponse(idx.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        snap = runner.snapshot_telemetry()
        return {
            "status": "ok",
            "version": __version__,
            "running": snap["running"],
            "source_status": snap["source_status"],
            "watchdog_ok": snap["watchdog_ok"],
            "backend": snap["backend"],
        }

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return runner.snapshot_telemetry()

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return runner.config.model_dump(mode="json")

    @app.put("/api/config")
    def update_config(payload: AppConfig) -> dict[str, Any]:
        runner.update_config(payload)
        try:
            save_config(payload, resolved_cfg_path)
        except Exception:
            pass
        return {"ok": True, "config": payload.model_dump(mode="json")}

    @app.post("/api/control/start")
    def control_start(req: StartRequest) -> dict[str, Any]:
        runner.start(source=req.source, confidence_threshold=req.confidence_threshold)
        return {"ok": True, "source": runner.source, "running": runner.running}

    @app.post("/api/control/pause")
    def control_pause() -> dict[str, Any]:
        runner.pause()
        return {"ok": True, "paused": runner.paused}

    @app.post("/api/control/stop")
    def control_stop() -> dict[str, Any]:
        runner.stop()
        return {"ok": True, "running": runner.running}

    @app.post("/api/control/reset")
    def control_reset() -> dict[str, Any]:
        runner.reset_stats()
        return {"ok": True}

    @app.post("/api/control/threshold")
    def control_threshold(req: ThresholdRequest) -> dict[str, Any]:
        val = runner.set_threshold(req.confidence_threshold)
        return {"ok": True, "confidence_threshold": val}

    @app.post("/api/control/mark-sample")
    def control_mark_sample() -> dict[str, Any]:
        label = runner.mark_pending_sample()
        if not label:
            raise HTTPException(status_code=400, detail="Start monitoring first before marking a sample.")
        return {"ok": True, "label": label}

    @app.post("/api/control/upload-video")
    async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = Path(file.filename or "upload.mp4").name
        videos_dir = runner.config.resolve_path(runner.config.paths.videos_dir, resolved_base)
        videos_dir.mkdir(parents=True, exist_ok=True)
        dest = videos_dir / filename
        content = await file.read()
        dest.write_bytes(content)
        return {"ok": True, "path": str(dest), "filename": filename}

    @app.post("/api/diagnose")
    def diagnose(req: DiagnoseRequest) -> dict[str, Any]:
        snap = runner.snapshot_telemetry()
        advisor = GrokLineAdvisor(runner.config.grok)
        report = advisor.diagnose(
            summary=snap["summary"],
            recent_events=snap["recent_events"],
            api_key_override=req.api_key,
        )
        return report.to_dict()

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        runs_dir = runner.config.resolve_path(runner.config.paths.runs_dir, resolved_base)
        records = load_run_records(runs_dir)
        items = [
            {
                "id": r["name"],
                "source": r["data"].get("source", ""),
                "cycles": r["data"].get("summary", {}).get("completed_cycles", 0),
                "avg_ct_sec": r["data"].get("summary", {}).get("avg_ct_sec"),
                "pass_rate_pct": r["data"].get("summary", {}).get("pass_rate_pct"),
            }
            for r in reversed(records)
        ]
        return {"runs": items}

    @app.get("/api/report", response_class=HTMLResponse)
    def production_report(run_id: str | None = None) -> HTMLResponse:
        runs_dir = runner.config.resolve_path(runner.config.paths.runs_dir, resolved_base)
        single = (runs_dir / Path(run_id).name) if run_id else None
        records = load_run_records(runs_dir, single_run_dir=single)
        if not records:
            snap = runner.snapshot_telemetry()
            records = [
                {
                    "name": snap.get("run_id") or "live-session",
                    "data": {
                        "source": snap["source"],
                        "summary": snap["summary"],
                        "events": list(reversed(snap["recent_events"])),
                    },
                }
            ]
        stats = aggregate_runs(records)
        station_stats = aggregate_by_station(records)
        return HTMLResponse(render_report_html(stats, records, station_stats))

    @app.get("/stream/video")
    async def video_stream() -> Response:
        if runner.get_latest_jpeg() is None:
            return Response(status_code=204)

        async def frame_gen():
            while runner.running:
                jpg = runner.get_latest_jpeg()
                if jpg is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                await asyncio.sleep(0.05)

        return StreamingResponse(frame_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(runner.snapshot_telemetry())
                await asyncio.sleep(0.08)
        except (WebSocketDisconnect, Exception):
            pass

    return app
