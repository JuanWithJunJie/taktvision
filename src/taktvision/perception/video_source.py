"""Video stream adapters (file / USB / RTSP with auto-reconnect) and synthetic Demo source."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from taktvision.config import SopStepConfig


@dataclass
class FramePacket:
    frame_index: int
    t_sec: float
    bgr: Any = None
    demo_hands: list[dict[str, Any]] | None = None
    demo_active_label: str | None = None
    demo_confidence: float = 0.0


def is_live_source(source: str) -> bool:
    s = source.strip().lower()
    return s == "demo" or s.isdigit() or s.startswith(("rtsp://", "http://", "https://"))


class OpenCVStreamSource:
    """Reads frames from local video file, USB webcam, or RTSP stream."""

    def __init__(
        self,
        source: str,
        max_reconnect_attempts: int = 5,
        reconnect_delay_sec: float = 2.0,
    ) -> None:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "opencv-python is required for video/camera sources. "
                "Install with: pip install -e '.[vision]'"
            ) from exc

        self._cv2 = cv2
        self.source = source
        self.live = is_live_source(source) and source.lower() != "demo"
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_delay_sec = reconnect_delay_sec
        self._cap: Any = None
        self._fps: float = 30.0
        self._t0: float | None = None
        self._frame_idx: int = 0

    def open(self) -> None:
        src = int(self.source) if self.source.isdigit() else self.source
        self._cap = self._cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")
        self._fps = float(self._cap.get(self._cv2.CAP_PROP_FPS) or 30.0)
        self._t0 = time.monotonic() if self.live else None
        self._frame_idx = 0

    def read(
        self,
        on_source_event: Callable[[str, dict], None] | None = None,
    ) -> FramePacket | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok:
            if not self.live:
                return None
            if on_source_event:
                on_source_event("lost", {})
            if not self._try_reconnect(on_source_event):
                if on_source_event:
                    on_source_event("failed", {})
                return None
            ok, frame = self._cap.read()
            if not ok:
                return None

        t_sec = (
            time.monotonic() - self._t0
            if self._t0 is not None
            else self._frame_idx / max(self._fps, 1.0)
        )
        pkt = FramePacket(frame_index=self._frame_idx, t_sec=t_sec, bgr=frame)
        self._frame_idx += 1
        return pkt

    def _try_reconnect(
        self,
        on_source_event: Callable[[str, dict], None] | None = None,
    ) -> bool:
        src = int(self.source) if self.source.isdigit() else self.source
        for attempt in range(1, self.max_reconnect_attempts + 1):
            if on_source_event:
                on_source_event(
                    "reconnecting",
                    {"attempt": attempt, "max_attempts": self.max_reconnect_attempts},
                )
            time.sleep(self.reconnect_delay_sec)
            new_cap = self._cv2.VideoCapture(src)
            if new_cap.isOpened():
                if self._cap is not None:
                    self._cap.release()
                self._cap = new_cap
                if on_source_event:
                    on_source_event("reconnected", {})
                return True
        return False

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class DemoStreamSource:
    """Zero-dependency synthetic manufacturing station stream for instant Web dashboard demos.

    Produces smooth dual-hand 21-point articulated skeletons moving across workstation zones
    (feeder tray, peel fixture, inspection lamp, output bin) matching configured SOP steps.
    """

    def __init__(self, steps: list[SopStepConfig], fps: float = 20.0) -> None:
        self.steps = steps
        self.fps = max(5.0, fps)
        self._frame_idx = 0
        self._t0 = 0.0
        self._phase_idx = 0
        self._phase_started = 0.0
        self._cycle_num = 1
        self._phase_duration = self._pick_duration(0, 1)

    def _pick_duration(self, step_idx: int, cycle_num: int) -> float:
        base = self.steps[step_idx].target_sec or 2.6
        # Inject realistic variation: occasional slow step on cycle 3, step 2
        if cycle_num % 3 == 0 and step_idx == min(2, len(self.steps) - 1):
            return round(base * 1.65, 2)
        jitter = 0.12 * math.sin(cycle_num * 1.7 + step_idx * 2.3)
        return max(1.3, round(base * (0.95 + jitter), 2))

    def open(self) -> None:
        self._frame_idx = 0
        self._t0 = time.monotonic()
        self._phase_idx = 0
        self._phase_started = 0.0
        self._cycle_num = 1
        self._phase_duration = self._pick_duration(0, 1)

    def read(
        self,
        on_source_event: Callable[[str, dict], None] | None = None,
    ) -> FramePacket | None:
        del on_source_event
        t_sec = time.monotonic() - self._t0
        elapsed = t_sec - self._phase_started
        if elapsed >= self._phase_duration:
            self._phase_idx = (self._phase_idx + 1) % len(self.steps)
            if self._phase_idx == 0:
                self._cycle_num += 1
            self._phase_started = t_sec
            self._phase_duration = self._pick_duration(self._phase_idx, self._cycle_num)
            elapsed = 0.0

        progress = min(1.0, elapsed / max(self._phase_duration, 0.1))
        active_step = self.steps[self._phase_idx]

        # Build two smooth 21-point synthetic hands moving over the active station zone
        n_steps = max(len(self.steps), 1)
        zone_x = 0.18 + (0.64 * (self._phase_idx / max(n_steps - 1, 1))) if n_steps > 1 else 0.5
        zone_y = 0.54 + 0.06 * math.sin(self._phase_idx * 1.4)
        hands = [
            self._make_hand(zone_x - 0.08, zone_y, t_sec, side=-1, phase=self._phase_idx),
            self._make_hand(zone_x + 0.08, zone_y, t_sec, side=1, phase=self._phase_idx),
        ]

        # Confidence ramps up smoothly during the second half of the step window
        conf = 0.18 + 0.74 * max(0.0, min(1.0, (progress - 0.42) / 0.38))
        pkt = FramePacket(
            frame_index=self._frame_idx,
            t_sec=t_sec,
            bgr=None,
            demo_hands=hands,
            demo_active_label=active_step.label,
            demo_confidence=round(conf, 4),
        )
        self._frame_idx += 1
        return pkt

    @staticmethod
    def _make_hand(cx: float, cy: float, t: float, side: int, phase: int) -> dict[str, Any]:
        dx = 0.028 * math.sin(t * 3.2 + phase) * side
        dy = 0.022 * math.cos(t * 2.6 + phase * 0.7)
        wx, wy = cx + dx, cy + dy + 0.12
        # 21 MediaPipe-ordered landmarks (wrist + 5 fingers x 4 joints)
        lms: list[list[float]] = [[wx, wy, 0.0]]
        finger_angles = [-0.65, -0.32, -0.02, 0.28, 0.58]
        finger_lengths = [0.065, 0.105, 0.118, 0.108, 0.088]
        curl = 0.18 * math.sin(t * 4.0 + phase)
        for fi, (ang, length) in enumerate(zip(finger_angles, finger_lengths, strict=True)):
            a = ang * side
            for seg in range(1, 5):
                frac = seg / 4.0
                bend = curl * (frac ** 2) * (1.0 if fi > 0 else -0.6)
                px = wx + math.sin(a + bend) * length * frac
                py = wy - math.cos(a + bend) * length * frac
                pz = -0.02 * frac
                lms.append([round(px, 4), round(py, 4), round(pz, 4)])
        return {"hand_index": 0 if side < 0 else 1, "landmarks": lms}

    def close(self) -> None:
        return None
