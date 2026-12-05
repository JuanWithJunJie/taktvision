# TaktVision

**Real-Time AI SOP Compliance, Takt Time Analytics & Web Control Room for Manufacturing Stations**

[中文文档 (README_CN.md)](README_CN.md)

TaktVision is an open-source industrial vision and operations telemetry system built for manual assembly and inspection stations. It combines position-invariant **252-dim hand kinematics**, a lightweight **Dilated Residual 1D-TCN (`ActionTCN`)** with **ONNX Runtime** edge export, a UI-agnostic **dynamic N-step SOP state machine**, a real-time **FastAPI + WebSocket Web Control Room**, and optional **xAI Grok (`grok-4.7`)** Lean Kaizen bottleneck diagnostics.

---

## Highlights

- **10-Second Zero-Hardware Demo**: Run `taktvision serve --demo` with zero GPU or camera setup to experience the live dual-hand workstation simulator, Takt Time charts, bottleneck bars, and Grok diagnostics in your browser.
- **Position- & Scale-Invariant Hand Kinematics (252-dim)**: Encodes up to 2 hands (21 landmarks each) relative to the wrist origin, normalized by palm span, plus frame-to-frame temporal velocity—robust across camera angles and operator height.
- **ActionTCN + ONNX Edge Deployment**: Dilated residual 1D convolutions with temporal attention pooling (`src/taktvision/modeling/tcn.py`), exportable via `taktvision export-onnx` for PyTorch-free CPU deployment.
- **Dynamic N-Step SOP Configuration**: Define arbitrary operation sequences, per-step target durations, and station Takt Time targets in `config.yaml` or hot-edit them directly from the Web UI.
- **Production-Grade Telemetry & Data Loop**:
  - Real-time USB camera / RTSP auto-reconnect + inference watchdog heartbeat
  - Step duration, Cycle Time (CT), Takt adherence rate, and cross-cycle slow-step anomaly flags
  - Automatic hard-negative sample capture on timeouts + one-click manual sample flagging (`taktvision ingest`)
  - MES HTTP JSON webhook reporting + standalone offline HTML/SVG multi-station reports
- **xAI Grok Line Diagnostics**: Integrates with xAI's API (`https://api.x.ai/v1/chat/completions`, default `grok-4.7` via `XAI_API_KEY`) to diagnose bottlenecks and recommend Lean workstation improvements, with a deterministic offline Lean analyzer fallback.

---

## Architecture

```text
Video Source (Demo Simulator / Local File / USB Camera / RTSP + Auto-Reconnect)
   │
   ▼
Hand Tracker (MediaPipe Hands) ──► HandKinematicsEncoder (252-dim: Wrist-Relative Pose + Velocity)
   │
   ▼
TemporalPredictor (Multi-scale ActionTCN via ONNX Runtime / PyTorch / Demo + EMA Smoothing)
   │
   ▼
SopSequenceEngine (Pure-Python N-step State Machine: Cooldown · Hit Streak · Timeout · Takt CT · Quality)
   │
   ├──► FastAPI Web Control Room (/ws/telemetry · /stream/video · Dynamic SOP Config · Live Charts)
   ├──► GrokLineAdvisor (xAI Grok API / Offline Kaizen Diagnostics)
   ├──► MesWebhookClient (Cycle-Completion HTTP JSON Push)
   └──► Offline HTML+SVG Multi-Station Reports & Hard-Negative Retraining Loop
```

---

## Quick Start

### 1. Install (Core + Web Control Room)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e .
```

### 2. Launch Instant Demo Dashboard

```bash
taktvision serve --demo
```

Open **http://127.0.0.1:8000** in your browser. You will see:
- Live animated dual-hand workstation simulator & real-time telemetry HUD
- Dynamic SOP step cards with confidence meters and elapsed timers
- Cycle Time trend vs dashed Takt Target line & per-step bottleneck bars
- One-click **Grok Diagnostics**, **Flag Sample**, **HTML Report**, and **SOP Config Editor**

### 3. Enable Real Camera / Video / TCN Training (Optional Vision Extra)

```bash
pip install -e ".[vision]"
```

Place training videos in `data/videos/`, annotate intervals in `data/sample_timeline.csv`, then run:

```bash
taktvision extract                          # Extract 252-dim wrist-relative kinematics (.npy)
taktvision train --epochs 60                # Train Dilated Residual ActionTCN
taktvision export-onnx                      # Export ONNX model for lightweight edge inference
taktvision serve                            # Launch Web dashboard and select Camera / RTSP / Upload Video
```

---

## CLI Reference

| Command | Description |
|---|---|
| `taktvision serve [--demo] [--host 127.0.0.1] [--port 8000]` | Start FastAPI Web Control Room |
| `taktvision extract [--video FILE \| --video-dir DIR]` | Extract 252-dim hand kinematics features |
| `taktvision train [--epochs 60] [--lr 1e-3] [--val-video NAME]` | Train `ActionTCN` model |
| `taktvision export-onnx` | Export PyTorch checkpoint to ONNX |
| `taktvision ingest [--clean]` | Merge captured hard-negative samples into training set |
| `taktvision report [--run-dir DIR] [--output production_report.html]` | Generate offline HTML+SVG production report |
| `taktvision diagnose [--run-dir DIR]` | Run xAI Grok (or offline Lean) bottleneck analysis |

---

## Enabling Live xAI Grok Diagnostics

Set your xAI API key before starting the server (or paste a session-only key inside the Web UI panel):

```bash
# Linux / macOS
export XAI_API_KEY="xai-..."
taktvision serve --demo

# Windows PowerShell
$env:XAI_API_KEY="xai-..."
taktvision serve --demo
```

When `XAI_API_KEY` is not set, TaktVision automatically uses its built-in offline Lean heuristic analyzer so factory intranets work seamlessly without internet access.

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

---

## License

Released under the [MIT License](LICENSE).
