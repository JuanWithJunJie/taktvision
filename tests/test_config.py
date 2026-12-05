"""Tests for YAML configuration and dynamic N-step SOP definitions."""

from pathlib import Path

from taktvision.config import AppConfig, SopStepConfig, load_config, save_config


def test_default_config_has_four_steps():
    cfg = AppConfig()
    assert len(cfg.steps) == 4
    assert cfg.station.takt_target_sec == 12.0
    assert cfg.grok.model == "grok-4.7"


def test_save_and_reload_custom_n_step_config(tmp_path: Path):
    cfg = AppConfig(
        steps=[
            SopStepConfig(code="S1", label="load_pcb", display_name="Load PCB", target_sec=2.0),
            SopStepConfig(code="S2", label="solder_check", display_name="Solder Check", target_sec=3.0),
            SopStepConfig(code="S3", label="bolt_cover", display_name="Bolt Cover", target_sec=4.0),
            SopStepConfig(code="S4", label="scan_qr", display_name="Scan QR", target_sec=1.5),
            SopStepConfig(code="S5", label="pack_box", display_name="Pack Box", target_sec=2.5),
        ]
    )
    cfg.station.takt_target_sec = 15.0
    path = tmp_path / "custom.yaml"
    save_config(cfg, path)

    reloaded = load_config(path)
    assert len(reloaded.steps) == 5
    assert reloaded.steps[3].label == "scan_qr"
    assert reloaded.station.takt_target_sec == 15.0
