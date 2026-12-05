"""Pure-Python N-step SOP sequence state machine and Takt Time analytics engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum

from taktvision.config import AppConfig, SopStepConfig


class StepStatus(str, Enum):
    IDLE = "idle"
    ACTIVE = "active"
    COMPLETED = "completed"
    SLOW = "slow"
    TIMEOUT = "timeout"


@dataclass
class StepProgress:
    index: int
    code: str
    label: str
    display_name: str
    target_sec: float | None = None
    min_confidence: float | None = None
    status: StepStatus = StepStatus.IDLE
    confidence: float = 0.0
    hit_streak: int = 0
    started_at_sec: float | None = None
    completed_at_sec: float | None = None
    duration_sec: float | None = None
    quality: str = "pending"
    snapshot_rel: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class EngineEvent:
    event_id: int
    kind: str  # "step_completed" | "step_timeout" | "cycle_completed"
    cycle: int
    step_code: str
    step_label: str
    step_name: str
    started_at_sec: float
    ended_at_sec: float
    duration_sec: float
    quality: str  # "normal" | "slow" | "timeout" | "on_takt" | "over_takt"
    timestamp_iso: str
    snapshot_rel: str = ""
    cycle_time_sec: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameEvaluation:
    frame_index: int
    t_sec: float
    top_label: str
    top_confidence: float
    expected_code: str
    expected_label: str
    expected_name: str
    expected_confidence: float
    hit_streak: int
    confirm_frames: int
    stage_elapsed_sec: float
    top_candidates: list[dict[str, float | str]]
    emitted_events: list[EngineEvent] = field(default_factory=list)
    capture_snapshot_for: StepProgress | None = None
    flag_timeout_sample_label: str | None = None


def _utc_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


class SopSequenceEngine:
    """Deterministic, UI-agnostic state machine for sequential manufacturing SOPs."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.steps_cfg: list[SopStepConfig] = list(config.steps)
        self.reset()

    def reset(self) -> None:
        self.cycle: int = 1
        self.completed_cycles: int = 0
        self.active_index: int = 0
        self.stage_entered_at_sec: float | None = None
        self.cycle_started_at_sec: float | None = None
        self.frame_count: int = 0
        self.last_t_sec: float = 0.0
        self._event_seq: int = 0

        self.pass_steps: int = 0
        self.slow_steps: int = 0
        self.timeout_steps: int = 0
        self.cycle_times: list[float] = []
        self.on_takt_cycles: int = 0
        self.step_duration_history: dict[str, list[float]] = {
            s.label: [] for s in self.steps_cfg
        }
        self.step_timeout_counts: dict[str, int] = {
            s.label: 0 for s in self.steps_cfg
        }
        self.events: list[EngineEvent] = []
        self.steps: list[StepProgress] = self._build_cycle_steps()
        if self.steps:
            self.steps[0].status = StepStatus.ACTIVE

    def _build_cycle_steps(self) -> list[StepProgress]:
        return [
            StepProgress(
                index=idx,
                code=s.code,
                label=s.label,
                display_name=s.display_name,
                target_sec=s.target_sec,
                min_confidence=s.min_confidence,
            )
            for idx, s in enumerate(self.steps_cfg)
        ]

    @property
    def current_step(self) -> StepProgress:
        return self.steps[self.active_index]

    def update_threshold(self, confidence_threshold: float) -> None:
        self.config.engine.confidence_threshold = max(0.01, min(1.0, float(confidence_threshold)))

    def step(
        self,
        t_sec: float,
        probs: dict[str, float],
        frame_index: int | None = None,
    ) -> FrameEvaluation:
        """Advance state machine by one frame with class probability map."""
        if frame_index is None:
            frame_index = self.frame_count
        self.frame_count = frame_index + 1
        self.last_t_sec = t_sec

        if self.stage_entered_at_sec is None:
            self.stage_entered_at_sec = t_sec

        cur = self.current_step
        cur.status = StepStatus.ACTIVE

        # Rank non-background predictions for live telemetry
        ranked = sorted(
            ((k, float(v)) for k, v in probs.items() if k != "background"),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_label = ranked[0][0] if ranked else "background"
        top_conf = ranked[0][1] if ranked else float(probs.get("background", 0.0))
        top_candidates = [
            {"label": lbl, "confidence": round(score, 4)} for lbl, score in ranked[:3]
        ]

        stage_elapsed = max(0.0, t_sec - self.stage_entered_at_sec)
        raw_expected = float(probs.get(cur.label, 0.0))

        # Apply transition cooldown guard to suppress residual motion from previous step
        in_cooldown = stage_elapsed < self.config.engine.transition_cooldown_sec
        effective_conf = 0.0 if in_cooldown else raw_expected

        threshold = (
            cur.min_confidence
            if cur.min_confidence is not None
            else self.config.engine.confidence_threshold
        )

        if effective_conf >= threshold:
            if cur.started_at_sec is None:
                cur.started_at_sec = t_sec
                if self.active_index == 0 and self.cycle_started_at_sec is None:
                    self.cycle_started_at_sec = t_sec
            cur.hit_streak += 1
        else:
            cur.hit_streak = 0

        cur.confidence = effective_conf

        evaluation = FrameEvaluation(
            frame_index=frame_index,
            t_sec=t_sec,
            top_label=top_label,
            top_confidence=top_conf,
            expected_code=cur.code,
            expected_label=cur.label,
            expected_name=cur.display_name,
            expected_confidence=effective_conf,
            hit_streak=cur.hit_streak,
            confirm_frames=self.config.engine.confirm_frames,
            stage_elapsed_sec=round(
                max(0.0, t_sec - (cur.started_at_sec if cur.started_at_sec is not None else self.stage_entered_at_sec)),
                3,
            ),
            top_candidates=top_candidates,
        )

        if cur.hit_streak >= self.config.engine.confirm_frames:
            ev, completed_step = self._complete_current_step(t_sec)
            evaluation.emitted_events.append(ev)
            evaluation.capture_snapshot_for = completed_step
            cycle_ev = self._advance_pointer(t_sec)
            if cycle_ev is not None:
                evaluation.emitted_events.append(cycle_ev)
        elif stage_elapsed > self.config.engine.step_timeout_sec:
            ev = self._timeout_current_step(t_sec)
            evaluation.emitted_events.append(ev)
            evaluation.flag_timeout_sample_label = cur.label
            cycle_ev = self._advance_pointer(t_sec)
            if cycle_ev is not None:
                evaluation.emitted_events.append(cycle_ev)

        return evaluation

    def _is_slow(self, step: StepProgress, duration_sec: float) -> bool:
        ratio = self.config.engine.slow_ratio_threshold
        hist = self.step_duration_history.setdefault(step.label, [])
        slow_by_hist = len(hist) >= 2 and duration_sec > (sum(hist) / len(hist)) * ratio
        slow_by_target = step.target_sec is not None and duration_sec > step.target_sec * ratio
        return slow_by_hist or slow_by_target

    def _complete_current_step(self, t_sec: float) -> tuple[EngineEvent, StepProgress]:
        cur = self.current_step
        # Cycle 1 OP1 starts on first detected motion; subsequent steps measure continuous Takt flow
        if self.completed_cycles == 0 and self.active_index == 0 and cur.started_at_sec is not None:
            start_sec = cur.started_at_sec
        else:
            start_sec = self.stage_entered_at_sec if self.stage_entered_at_sec is not None else (cur.started_at_sec or t_sec)
        duration_sec = round(max(0.0, t_sec - start_sec), 3)
        is_slow = self._is_slow(cur, duration_sec)

        self.step_duration_history.setdefault(cur.label, []).append(duration_sec)
        cur.completed_at_sec = t_sec
        cur.duration_sec = duration_sec
        cur.quality = "slow" if is_slow else "normal"
        cur.status = StepStatus.SLOW if is_slow else StepStatus.COMPLETED

        self.pass_steps += 1
        if is_slow:
            self.slow_steps += 1

        self._event_seq += 1
        ev = EngineEvent(
            event_id=self._event_seq,
            kind="step_completed",
            cycle=self.cycle,
            step_code=cur.code,
            step_label=cur.label,
            step_name=cur.display_name,
            started_at_sec=round(start_sec, 3),
            ended_at_sec=round(t_sec, 3),
            duration_sec=duration_sec,
            quality=cur.quality,
            timestamp_iso=_utc_iso(),
        )
        self.events.append(ev)
        return ev, cur

    def _timeout_current_step(self, t_sec: float) -> EngineEvent:
        cur = self.current_step
        start_sec = cur.started_at_sec if cur.started_at_sec is not None else (self.stage_entered_at_sec or t_sec)
        duration_sec = round(max(0.0, t_sec - start_sec), 3)

        cur.completed_at_sec = t_sec
        cur.duration_sec = duration_sec
        cur.quality = "timeout"
        cur.status = StepStatus.TIMEOUT

        self.timeout_steps += 1
        self.step_timeout_counts[cur.label] = self.step_timeout_counts.get(cur.label, 0) + 1

        self._event_seq += 1
        ev = EngineEvent(
            event_id=self._event_seq,
            kind="step_timeout",
            cycle=self.cycle,
            step_code=cur.code,
            step_label=cur.label,
            step_name=cur.display_name,
            started_at_sec=round(start_sec, 3),
            ended_at_sec=round(t_sec, 3),
            duration_sec=duration_sec,
            quality="timeout",
            timestamp_iso=_utc_iso(),
        )
        self.events.append(ev)
        return ev

    def _advance_pointer(self, t_sec: float) -> EngineEvent | None:
        self.active_index += 1
        self.stage_entered_at_sec = t_sec

        if self.active_index < len(self.steps):
            self.steps[self.active_index].status = StepStatus.ACTIVE
            return None

        # Cycle finished
        cycle_start = self.cycle_started_at_sec if self.cycle_started_at_sec is not None else (
            self.steps[0].started_at_sec if self.steps and self.steps[0].started_at_sec is not None else t_sec
        )
        cycle_time = round(max(0.0, t_sec - cycle_start), 3)
        self.cycle_times.append(cycle_time)
        self.completed_cycles += 1

        takt_target = self.config.station.takt_target_sec
        on_takt = cycle_time <= takt_target
        if on_takt:
            self.on_takt_cycles += 1

        self._event_seq += 1
        cycle_ev = EngineEvent(
            event_id=self._event_seq,
            kind="cycle_completed",
            cycle=self.cycle,
            step_code="CYCLE",
            step_label="cycle_completed",
            step_name=f"Cycle #{self.cycle}",
            started_at_sec=round(cycle_start, 3),
            ended_at_sec=round(t_sec, 3),
            duration_sec=cycle_time,
            quality="on_takt" if on_takt else "over_takt",
            timestamp_iso=_utc_iso(),
            cycle_time_sec=cycle_time,
        )
        self.events.append(cycle_ev)

        # Prepare next cycle
        self.cycle += 1
        self.active_index = 0
        self.cycle_started_at_sec = None
        self.steps = self._build_cycle_steps()
        if self.steps:
            self.steps[0].status = StepStatus.ACTIVE

        return cycle_ev

    def get_summary(self) -> dict:
        total_step_events = self.pass_steps + self.timeout_steps
        pass_rate = round(self.pass_steps / total_step_events * 100.0, 1) if total_step_events else 100.0
        avg_ct = round(sum(self.cycle_times) / len(self.cycle_times), 3) if self.cycle_times else None
        takt_adherence = (
            round(self.on_takt_cycles / self.completed_cycles * 100.0, 1)
            if self.completed_cycles
            else 100.0
        )
        step_breakdown = []
        for s in self.steps_cfg:
            durs = self.step_duration_history.get(s.label, [])
            avg_d = round(sum(durs) / len(durs), 3) if durs else None
            step_breakdown.append(
                {
                    "code": s.code,
                    "label": s.label,
                    "display_name": s.display_name,
                    "target_sec": s.target_sec,
                    "completed_count": len(durs),
                    "timeout_count": self.step_timeout_counts.get(s.label, 0),
                    "avg_duration_sec": avg_d,
                }
            )
        return {
            "station": self.config.station.model_dump(),
            "current_cycle": self.cycle,
            "completed_cycles": self.completed_cycles,
            "pass_steps": self.pass_steps,
            "slow_steps": self.slow_steps,
            "timeout_steps": self.timeout_steps,
            "pass_rate_pct": pass_rate,
            "takt_target_sec": self.config.station.takt_target_sec,
            "takt_adherence_pct": takt_adherence,
            "latest_ct_sec": self.cycle_times[-1] if self.cycle_times else None,
            "avg_ct_sec": avg_ct,
            "cycle_times_sec": list(self.cycle_times),
            "step_breakdown": step_breakdown,
        }

    def get_state_dict(self) -> dict:
        return {
            "summary": self.get_summary(),
            "active_index": self.active_index,
            "steps": [s.to_dict() for s in self.steps],
            "recent_events": [e.to_dict() for e in reversed(self.events[-40:])],
        }
