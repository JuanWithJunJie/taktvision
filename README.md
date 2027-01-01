<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/art/midnight.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/art/sunset.svg" />
  <img src="docs/art/sunset.svg" width="100%" alt="TaktVision · A pixel inspection station on the night shift" />
</picture>

[简体中文](README_CN.md) · **[Demo](#quick-start)** · [Results](#find-the-slow-step) · [Camera](#connect-a-camera)

**TaktVision** tracks hand movements through each step of assembly. A station can meet its 12-second target while inspection runs late. The cycle report shows where the extra seconds went.

## Quick start

Run a simulated screen inspection station with Python 3.10+ (tested on 3.11). No camera, GPU or API key required. On Windows PowerShell, replace the `source` line with `.\.venv\Scripts\Activate.ps1`.

```bash
git clone https://github.com/JuanWithJunJie/taktvision.git
cd taktvision
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
taktvision serve --demo
```

Open the [cycle report](http://127.0.0.1:8000/api/report) after a few cycles. Refresh for a new snapshot. The [live state](http://127.0.0.1:8000/api/state) shows the current run as JSON. Look for `is_demo: true` and `backend: "demo-simulator"`.

> [!NOTE]
> The dashboard file `src/taktvision/web/static/index.html` is missing from this checkout. Opening `/` returns HTTP 500. The report, live state and [interactive API](http://127.0.0.1:8000/docs) work independently.

## Find the slow step

The [default station](config.yaml) has four steps. Every third cycle, the [simulator](src/taktvision/perception/video_source.py) holds the inspection action longer. Compare cycles 2 and 3 in `recent_events` and `summary.cycle_times_sec`.

| One demo run | Cycle 1 | Cycle 2 | Cycle 3 | Cycle 4 |
| --- | ---: | ---: | ---: | ---: |
| OP3 · Inspect (target 3.5 s) | 2.93 s | 3.20 s | **4.59 s** | 2.88 s |
| Full cycle (target 12 s) | 8.55 s | 8.63 s | **11.12 s** | 8.50 s |

All four units finished on time. Inspection took **1.39 seconds longer** in cycle 3 than in cycle 2. That difference is easy to miss if you only watch the total.

- **Cycle time** measures one trip through pick → peel → inspect → place. `takt_adherence_pct` counts the share of completed cycles within the target.
- **Step completion** counts confirmed steps versus timeouts. `pass_rate_pct` measures this ratio. Measure screen defects separately.
- **Demo timing** varies slightly. The simulator supplies labels. Use your own footage to evaluate recognition accuracy.

Save an HTML report with embedded charts or run diagnostics from a second terminal in the same environment. Use `--run-dir runs/<run_id>` to select one session.

```bash
taktvision report --output station.html
taktvision diagnose
```

## Connect a camera

Bring your own training clips and labels. The repository includes a [CSV template](data/sample_timeline.csv). Put clips in `data/videos/` and fill the CSV with one interval per action. Match `step_code` and `label` to [config.yaml](config.yaml).

```csv
video_name,step_code,label,start_sec,end_sec
sample.mp4,OP1,pick_unit,0.0,2.5
sample.mp4,OP2,peel_film,2.5,5.3
```

Stop the demo with Ctrl+C. Set `model.backend` to `onnx` in your config for explicit model selection. The default `auto` can fall back to the simulator when artifacts are missing.

```bash
python -m pip install -e ".[vision]"
taktvision extract
taktvision train --epochs 60
python -m pip install onnx onnxscript
taktvision export-onnx
taktvision serve
```

In [API docs](http://127.0.0.1:8000/docs), send `POST /api/control/start` with `{"source":"0"}` for the first USB camera, or supply a video path or RTSP URL. Check `/api/state` for `onnxruntime-tcn`. For PyTorch, keep `artifacts/tcn_sop.pt`, set the backend to `pytorch` and skip ONNX installation and export. Both backends use `artifacts/model_meta.json`.

## How it works

1. **Track hands.** MediaPipe tracks up to 21 landmarks per hand. Wrist-relative coordinates, palm normalization and frame-to-frame velocity produce 252 values per frame.
2. **Recognize actions.** [ActionTCN](src/taktvision/modeling/tcn.py) reads a sequence of frames. The [predictor](src/taktvision/modeling/predictor.py) smooths class scores before a step is confirmed.
3. **Time the sequence.** The SOP engine checks confidence, consecutive hits, cooldown and timeout. Edit the list of steps in the config or send a complete configuration to `PUT /api/config`.
4. **Review exceptions.** Listen on `/ws/telemetry`, view real video at `/stream/video`, or use `POST /api/control/mark-sample` to flag an example. Review pending samples before running `taktvision ingest`.

### Data and integrations

Keep the API on localhost. With no `XAI_API_KEY`, diagnostics use local rules. With Grok enabled and that key set, requesting diagnostics sends station metrics and recent events to xAI. The optional MES webhook sends completed cycles to your configured endpoint. It is off by default. Keep keys and production data out of Git.

### Command reference

| Command | Description |
|---|---|
| `taktvision serve [--demo] [--host 127.0.0.1] [--port 8000]` | Start the API. Add `--demo` to run the simulator. |
| `taktvision extract [--video FILE \| --video-dir DIR]` | Extract 252-dim hand kinematics features |
| `taktvision train [--epochs 60] [--lr 1e-3] [--val-video NAME]` | Train `ActionTCN` model |
| `taktvision export-onnx` | Export PyTorch checkpoint to ONNX |
| `taktvision ingest [--clean]` | Ingest pending samples. Check the labels first. |
| `taktvision report [--run-dir DIR] [--output production_report.html]` | Generate offline HTML+SVG production report |
| `taktvision diagnose [--run-dir DIR]` | Run xAI Grok (or offline Lean) bottleneck analysis |

Pass a custom config before the command, e.g. `taktvision --config station.yaml serve --demo`.

### Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
ruff check src tests
```

---

[Jero](https://github.com/JuanWithJunJie) · [MIT](LICENSE) · For a Chinese introduction to AI on the factory floor, see [30 天 AI 术语科普营](https://github.com/JuanWithJunJie/30-AI-).
