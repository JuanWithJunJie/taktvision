"""Configuration models and YAML loader for TaktVision."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class StationConfig(BaseModel):
    factory: str = "Shenzhen Smart Factory"
    line: str = "Line-A · Assembly"
    station: str = "ST-07 · Screen Prep & Check"
    shift: str = "Day Shift · Team A"
    takt_target_sec: float = Field(default=12.0, gt=0.0)


class SopStepConfig(BaseModel):
    code: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    target_sec: float | None = Field(default=None, gt=0.0)
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class VideoConfig(BaseModel):
    default_source: str = "demo"
    rtsp_url: str = ""
    max_reconnect_attempts: int = Field(default=5, ge=0)
    reconnect_delay_sec: float = Field(default=2.0, ge=0.1)
    stream_fps: float = Field(default=24.0, gt=1.0, le=120.0)


class ModelConfig(BaseModel):
    backend: Literal["auto", "demo", "onnx", "pytorch"] = "auto"
    weights_path: str = "artifacts/tcn_sop.pt"
    onnx_path: str = "artifacts/tcn_sop.onnx"
    metadata_path: str = "artifacts/model_meta.json"
    window_sizes: list[int] = Field(default_factory=lambda: [32, 48, 64])
    target_window: int = Field(default=48, ge=8)
    feature_dim: int = Field(default=252, ge=1)


class EngineConfig(BaseModel):
    confidence_threshold: float = Field(default=0.45, ge=0.01, le=1.0)
    confirm_frames: int = Field(default=4, ge=1, le=60)
    step_timeout_sec: float = Field(default=6.5, gt=0.5)
    transition_cooldown_sec: float = Field(default=0.6, ge=0.0)
    slow_ratio_threshold: float = Field(default=1.45, gt=1.0)
    watchdog_timeout_sec: float = Field(default=8.0, gt=1.0)
    save_snapshots: bool = True
    save_logs: bool = True


class MesConfig(BaseModel):
    enabled: bool = False
    endpoint: str = ""
    bearer_token: str = ""
    timeout_sec: float = Field(default=5.0, gt=0.5)


class GrokConfig(BaseModel):
    enabled: bool = True
    base_url: str = "https://api.x.ai/v1"
    model: str = "grok-4.7"
    api_key_env: str = "XAI_API_KEY"
    timeout_sec: float = Field(default=25.0, gt=1.0)
    language: str = "zh-CN"


class PathsConfig(BaseModel):
    runs_dir: str = "runs"
    pending_dir: str = "data/pending"
    features_dir: str = "data/features"
    videos_dir: str = "data/videos"
    timeline_csv: str = "data/sample_timeline.csv"


def default_steps() -> list[SopStepConfig]:
    return [
        SopStepConfig(code="OP1", label="pick_unit", display_name="取料 / Pick Unit", target_sec=2.5),
        SopStepConfig(code="OP2", label="peel_film", display_name="撕膜 / Peel Film", target_sec=2.8),
        SopStepConfig(code="OP3", label="visual_inspect", display_name="外观检测 / Inspect", target_sec=3.5),
        SopStepConfig(code="OP4", label="place_output", display_name="放料 / Place Output", target_sec=2.5),
    ]


class AppConfig(BaseModel):
    station: StationConfig = Field(default_factory=StationConfig)
    steps: list[SopStepConfig] = Field(default_factory=default_steps, min_length=1)
    video: VideoConfig = Field(default_factory=VideoConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    mes: MesConfig = Field(default_factory=MesConfig)
    grok: GrokConfig = Field(default_factory=GrokConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    def resolve_path(self, rel_or_abs: str, base_dir: Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (base_dir / p)


def load_config(path: Path | None = None) -> AppConfig:
    """Load YAML config; falls back to defaults when file is absent."""
    if path is None:
        candidate = Path.cwd() / "config.yaml"
        if candidate.exists():
            path = candidate
    if path is None or not path.exists():
        return AppConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)


def save_config(cfg: AppConfig, path: Path) -> None:
    """Persist configuration back to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = cfg.model_dump(mode="json")
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
