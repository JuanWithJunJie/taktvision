"""Thread-safe runtime coordinator for live camera/video/demo SOP execution."""

from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from taktvision.config import AppConfig
from taktvision.engine.state_machine import EngineEvent, SopSequenceEngine
from taktvision.integrations.mes import MesWebhookClient
from taktvision.modeling.predictor import TemporalPredictor, build_predictor
from taktvision.perception.features import HandKinematicsEncoder
from taktvision.perception.video_source import DemoStreamSource, OpenCVStreamSource


class PipelineRunner:
    """Runs perception -> TCN/ONNX/Demo predictor -> SOP state machine on a background thread."""

    def __init__(self, config: AppConfig, base_dir: Path) -> None:
        self.config = config
        self.base_dir = base_dir
        self._lock = threading.RLock()
        self.engine = SopSequenceEngine(config)
        self.mes_client = MesWebhookClient(config.mes)

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self.running: bool = False
        self.paused: bool = False
        self.source: str = config.video.default_source or "demo"
        self.backend_name: str = "idle"
        self.source_status: str = "idle"  # idle | running | paused | lost | reconnecting | failed | completed
        self.last_error: str = ""
        self.last_heartbeat: float = time.monotonic()

        self._latest_jpeg: bytes | None = None
        self._latest_hands: list[dict[str, Any]] = []
        self._latest_frame_meta: dict[str, Any] = {
            "frame_index": 0,
            "t_sec": 0.0,
            "top_label": "background",
            "top_confidence": 0.0,
            "expected_code": config.steps[0].code if config.steps else "",
            "expected_label": config.steps[0].label if config.steps else "",
            "expected_name": config.steps[0].display_name if config.steps else "",
            "expected_confidence": 0.0,
            "hit_streak": 0,
            "confirm_frames": config.engine.confirm_frames,
            "stage_elapsed_sec": 0.0,
            "top_candidates": [],
        }

        self._predictor: TemporalPredictor | None = None
        self.run_dir: Path | None = None

    def update_config(self, new_config: AppConfig) -> None:
        was_running = self.running
        prev_source = self.source
        if was_running:
            self.stop()
        with self._lock:
            self.config = new_config
            self.engine = SopSequenceEngine(new_config)
            self.mes_client = MesWebhookClient(new_config.mes)
        if was_running:
            self.start(prev_source)

    def start(self, source: str | None = None, confidence_threshold: float | None = None) -> None:
        if self.running:
            self.stop()

        with self._lock:
            if source is not None and source.strip():
                self.source = source.strip()
            if confidence_threshold is not None:
                self.config.engine.confidence_threshold = max(0.01, min(1.0, float(confidence_threshold)))
            self.engine = SopSequenceEngine(self.config)
            self.last_error = ""
            self.paused = False
            self.running = True
            self.source_status = "running"
            self.last_heartbeat = time.monotonic()
            self._latest_jpeg = None
            self._latest_hands = []
            self._stop_event.clear()
            self._pause_event.clear()

        self._thread = threading.Thread(target=self._run_loop, name="taktvision-runner", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        with self._lock:
            if not self.running:
                return
            self.paused = not self.paused
            if self.paused:
                self._pause_event.set()
                self.source_status = "paused"
            else:
                self._pause_event.clear()
                self.source_status = "running"

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self.running = False
            self.paused = False
            if self.source_status in ("running", "paused", "reconnecting"):
                self.source_status = "idle"

    def reset_stats(self) -> None:
        with self._lock:
            self.engine.reset()

    def set_threshold(self, value: float) -> float:
        with self._lock:
            self.engine.update_threshold(value)
            return self.config.engine.confidence_threshold

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def mark_pending_sample(self) -> str | None:
        with self._lock:
            if not self.running or self._predictor is None:
                return None
            label = self.engine.current_step.label
            t_sec = self.engine.last_t_sec
            win = self._predictor.latest_window()
        if win is None:
            # In early frames, still capture a zero-padded demo/pending marker if needed
            win = np.zeros((self.config.model.target_window, self.config.model.feature_dim), dtype=np.float32)
        self._persist_pending_window(label, t_sec, win, reason="manual")
        return label

    def _init_run_dir(self) -> Path:
        runs_root = self.config.resolve_path(self.config.paths.runs_dir, self.base_dir)
        runs_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_src = (
            "demo"
            if self.source.lower() == "demo"
            else f"cam{self.source}"
            if self.source.isdigit()
            else "rtsp"
            if self.source.lower().startswith(("rtsp://", "http://", "https://"))
            else Path(self.source).stem
        )
        rd = runs_root / f"{safe_src}_{stamp}"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "snapshots").mkdir(exist_ok=True)
        return rd

    def _persist_pending_window(self, label: str, t_sec: float, window_arr: np.ndarray, reason: str) -> None:
        pending_dir = self.config.resolve_path(self.config.paths.pending_dir, self.base_dir)
        feats_dir = pending_dir / "features"
        feats_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{label}.npy"
        np.save(feats_dir / fname, window_arr.astype(np.float32))
        csv_path = pending_dir / "pending_labels.csv"
        write_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
        with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if write_hdr:
                writer.writerow(["source", "label", "reason", "t_sec", "saved_at", "file"])
            writer.writerow([self.source, label, reason, round(t_sec, 3), datetime.now().isoformat(timespec="seconds"), fname])

    def _save_run_logs(self) -> None:
        if not self.config.engine.save_logs or self.run_dir is None:
            return
        with self._lock:
            payload = {
                "source": self.source,
                "backend": self.backend_name,
                "summary": self.engine.get_summary(),
                "events": [e.to_dict() for e in self.engine.events],
            }
            events = list(self.engine.events)

        (self.run_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        csv_path = self.run_dir / "events.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "event_id", "kind", "cycle", "step_code", "step_label", "step_name",
                    "started_at_sec", "ended_at_sec", "duration_sec", "quality",
                    "timestamp_iso", "snapshot_rel", "cycle_time_sec",
                ],
                restval="",
            )
            writer.writeheader()
            for ev in events:
                writer.writerow(ev.to_dict())

    def _run_loop(self) -> None:
        is_demo = self.source.lower() == "demo"
        stream: Any = None
        tracker: Any = None
        cv2_mod: Any = None
        encoder = HandKinematicsEncoder()

        try:
            self.run_dir = self._init_run_dir()
            predictor = build_predictor(self.config, self.base_dir, force_demo=is_demo)
            with self._lock:
                self._predictor = predictor
                self.backend_name = predictor.backend_name

            if is_demo:
                stream = DemoStreamSource(self.config.steps, fps=self.config.video.stream_fps)
            else:
                import cv2  # type: ignore[import-not-found]

                from taktvision.perception.hand_tracker import HandTracker

                cv2_mod = cv2
                tracker = HandTracker()
                stream = OpenCVStreamSource(
                    self.source,
                    max_reconnect_attempts=self.config.video.max_reconnect_attempts,
                    reconnect_delay_sec=self.config.video.reconnect_delay_sec,
                )

            stream.open()
            frame_interval = 1.0 / max(self.config.video.stream_fps, 5.0)

            def on_source_event(kind: str, _meta: dict) -> None:
                with self._lock:
                    self.source_status = kind
                    if kind == "reconnected":
                        encoder.reset()
                        predictor.reset()
                        self.source_status = "running"

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self.last_heartbeat = time.monotonic()
                    time.sleep(0.05)
                    continue

                loop_t0 = time.monotonic()
                pkt = stream.read(on_source_event=on_source_event)
                if pkt is None:
                    with self._lock:
                        if self.source_status != "failed":
                            self.source_status = "completed"
                    break

                if is_demo:
                    hands = pkt.demo_hands or []
                    vis_frame = None
                else:
                    vis_frame, hands = tracker.process(pkt.bgr, draw=True)

                feat_vec = encoder.encode(hands)
                probs = predictor.predict(
                    feat_vec,
                    hint_label=pkt.demo_active_label,
                    hint_confidence=pkt.demo_confidence,
                )

                jpeg_bytes: bytes | None = None
                if vis_frame is not None and cv2_mod is not None:
                    ok_enc, buf = cv2_mod.imencode(".jpg", vis_frame, [int(cv2_mod.IMWRITE_JPEG_QUALITY), 80])
                    if ok_enc:
                        jpeg_bytes = buf.tobytes()

                emitted: list[EngineEvent] = []
                with self._lock:
                    ev_res = self.engine.step(pkt.t_sec, probs, frame_index=pkt.frame_index)
                    emitted = list(ev_res.emitted_events)
                    self.last_heartbeat = time.monotonic()
                    self._latest_hands = hands
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes
                    self._latest_frame_meta = {
                        "frame_index": ev_res.frame_index,
                        "t_sec": round(ev_res.t_sec, 2),
                        "top_label": ev_res.top_label,
                        "top_confidence": round(ev_res.top_confidence, 4),
                        "expected_code": ev_res.expected_code,
                        "expected_label": ev_res.expected_label,
                        "expected_name": ev_res.expected_name,
                        "expected_confidence": round(ev_res.expected_confidence, 4),
                        "hit_streak": ev_res.hit_streak,
                        "confirm_frames": ev_res.confirm_frames,
                        "stage_elapsed_sec": ev_res.stage_elapsed_sec,
                        "top_candidates": ev_res.top_candidates,
                    }

                    # Save snapshot on step completion when real frame is available
                    if (
                        ev_res.capture_snapshot_for is not None
                        and vis_frame is not None
                        and cv2_mod is not None
                        and self.config.engine.save_snapshots
                        and self.run_dir is not None
                    ):
                        step_obj = ev_res.capture_snapshot_for
                        sname = f"{step_obj.code}_{step_obj.label}_{pkt.t_sec:.2f}.jpg"
                        cv2_mod.imwrite(str(self.run_dir / "snapshots" / sname), vis_frame)
                        step_obj.snapshot_rel = f"snapshots/{sname}"
                        for item in emitted:
                            if item.kind == "step_completed":
                                item.snapshot_rel = step_obj.snapshot_rel

                # Auto-capture hard-negative window on timeout
                if ev_res.flag_timeout_sample_label is not None:
                    win = predictor.latest_window()
                    if win is not None:
                        self._persist_pending_window(ev_res.flag_timeout_sample_label, pkt.t_sec, win, reason="timeout")

                # MES webhook & incremental log save on cycle completion
                for item in emitted:
                    if item.kind == "cycle_completed":
                        self._save_run_logs()
                        with self._lock:
                            summary = self.engine.get_summary()
                        self.mes_client.report_cycle(
                            station=self.config.station,
                            cycle=item.cycle,
                            cycle_time_sec=item.cycle_time_sec or item.duration_sec,
                            avg_cycle_time_sec=summary.get("avg_ct_sec"),
                            steps=summary.get("step_breakdown", []),
                            source=self.source,
                        )

                if is_demo:
                    spent = time.monotonic() - loop_t0
                    sleep_for = frame_interval - spent
                    if sleep_for > 0:
                        time.sleep(sleep_for)

        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
                self.source_status = "failed"
        finally:
            if stream is not None:
                stream.close()
            if tracker is not None:
                tracker.close()
            self._save_run_logs()
            with self._lock:
                self.running = False

    def snapshot_telemetry(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            watchdog_ok = (
                not self.running
                or self.paused
                or (now - self.last_heartbeat) <= self.config.engine.watchdog_timeout_sec
            )
            state = self.engine.get_state_dict()
            return {
                "running": self.running,
                "paused": self.paused,
                "source": self.source,
                "is_demo": self.source.lower() == "demo",
                "backend": self.backend_name,
                "source_status": self.source_status,
                "watchdog_ok": watchdog_ok,
                "last_error": self.last_error,
                "confidence_threshold": self.config.engine.confidence_threshold,
                "frame": dict(self._latest_frame_meta),
                "hands": self._latest_hands,
                "has_video_stream": self._latest_jpeg is not None,
                "run_id": self.run_dir.name if self.run_dir else "",
                **state,
            }
