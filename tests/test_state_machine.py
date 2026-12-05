"""Tests for sequential N-step SOP state machine, cooldowns, timeouts, and Takt KPIs."""

from taktvision.config import AppConfig, SopStepConfig
from taktvision.engine.state_machine import SopSequenceEngine, StepStatus


def _make_config() -> AppConfig:
    cfg = AppConfig(
        steps=[
            SopStepConfig(code="OP1", label="step_a", display_name="Step A", target_sec=2.0),
            SopStepConfig(code="OP2", label="step_b", display_name="Step B", target_sec=2.0),
        ]
    )
    cfg.station.takt_target_sec = 5.0
    cfg.engine.confidence_threshold = 0.6
    cfg.engine.confirm_frames = 3
    cfg.engine.transition_cooldown_sec = 0.5
    cfg.engine.step_timeout_sec = 4.0
    cfg.engine.slow_ratio_threshold = 1.5
    return cfg


def test_cooldown_blocks_early_false_trigger_and_order_is_enforced():
    engine = SopSequenceEngine(_make_config())
    # During cooldown (t < 0.5s), high confidence must be suppressed
    ev = engine.step(0.2, {"step_a": 0.95})
    assert ev.expected_confidence == 0.0
    assert ev.hit_streak == 0

    # After cooldown, out-of-order step_b must NOT advance step_a
    for t in (0.6, 0.7, 0.8, 0.9):
        ev = engine.step(t, {"step_b": 0.99, "step_a": 0.1})
        assert engine.active_index == 0
        assert ev.emitted_events == []


def test_full_cycle_completion_and_takt_tracking():
    engine = SopSequenceEngine(_make_config())

    # Complete OP1 across 3 consecutive frames after cooldown
    engine.step(0.0, {"background": 1.0})
    engine.step(0.8, {"step_a": 0.8})
    engine.step(1.0, {"step_a": 0.85})
    res1 = engine.step(1.2, {"step_a": 0.9})
    assert len(res1.emitted_events) == 1
    assert res1.emitted_events[0].kind == "step_completed"
    assert res1.capture_snapshot_for is not None
    assert engine.active_index == 1

    # Complete OP2 after its 0.5s cooldown (entered at 1.2 -> ready >= 1.7)
    engine.step(1.9, {"step_b": 0.75})
    engine.step(2.1, {"step_b": 0.82})
    res2 = engine.step(2.3, {"step_b": 0.9})
    kinds = [e.kind for e in res2.emitted_events]
    assert kinds == ["step_completed", "cycle_completed"]

    summary = engine.get_summary()
    assert summary["completed_cycles"] == 1
    assert summary["current_cycle"] == 2
    assert summary["pass_rate_pct"] == 100.0
    assert summary["takt_adherence_pct"] == 100.0
    assert summary["latest_ct_sec"] == 1.5  # 2.3 - 0.8


def test_timeout_skip_flags_pending_sample_and_updates_metrics():
    engine = SopSequenceEngine(_make_config())
    engine.step(0.0, {"background": 1.0})
    res = engine.step(4.2, {"background": 0.95})

    assert res.flag_timeout_sample_label == "step_a"
    assert len(res.emitted_events) == 1
    assert res.emitted_events[0].kind == "step_timeout"
    assert engine.active_index == 1
    assert engine.steps[0].status == StepStatus.TIMEOUT
    assert engine.get_summary()["timeout_steps"] == 1
