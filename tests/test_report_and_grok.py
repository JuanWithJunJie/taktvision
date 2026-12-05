"""Tests for HTML production reporting, Grok advisor (offline & mocked API), and pending ingest."""

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from taktvision.config import AppConfig, GrokConfig
from taktvision.integrations.grok_advisor import GrokLineAdvisor
from taktvision.integrations.report import generate_production_report
from taktvision.modeling.trainer import ingest_pending_samples


def test_generate_html_report_with_multi_station_runs(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    for idx, (station_name, ct) in enumerate([("ST-01", 10.4), ("ST-02", 14.8)]):
        rd = runs_dir / f"run_{idx}"
        rd.mkdir(parents=True)
        payload = {
            "source": f"cam{idx}",
            "summary": {
                "station": {"station": station_name, "takt_target_sec": 12.0},
                "takt_target_sec": 12.0,
                "cycle_times_sec": [ct],
                "step_breakdown": [
                    {"code": "OP1", "label": "pick_unit", "display_name": "Pick", "avg_duration_sec": 2.4, "timeout_count": 0}
                ],
            },
            "events": [
                {"kind": "step_completed", "step_code": "OP1", "step_label": "pick_unit", "step_name": "Pick", "duration_sec": 2.4, "quality": "normal"},
                {"kind": "step_timeout", "step_code": "OP2", "step_label": "peel_film", "step_name": "Peel", "duration_sec": 6.5, "quality": "timeout"},
            ],
        }
        (rd / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "report.html"
    stats = generate_production_report(runs_dir, out)
    html_text = out.read_text(encoding="utf-8")
    assert stats["run_count"] == 2
    assert "ST-01" in html_text
    assert "ST-02" in html_text
    assert "<svg" in html_text


def test_grok_advisor_offline_fallback_and_mocked_live_call():
    summary = {
        "station": {"station": "ST-07", "takt_target_sec": 12.0},
        "completed_cycles": 3,
        "takt_target_sec": 12.0,
        "avg_ct_sec": 13.4,
        "takt_adherence_pct": 66.7,
        "pass_rate_pct": 91.7,
        "slow_steps": 2,
        "timeout_steps": 1,
        "step_breakdown": [
            {"code": "OP3", "label": "visual_inspect", "display_name": "Inspect", "target_sec": 3.5, "avg_duration_sec": 5.2, "timeout_count": 1}
        ],
    }

    advisor = GrokLineAdvisor(GrokConfig(api_key_env="UNSET_TEST_XAI_KEY"))
    offline = advisor.diagnose(summary, [])
    assert offline.provider == "local-heuristic"
    assert offline.bottleneck_step is not None
    assert "OP3" in offline.bottleneck_step

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"choices": [{"message": {"content": "### Bottleneck\nOP3 takes 5.2s."}}]}
    mock_resp.raise_for_status.return_value = None

    with patch("taktvision.integrations.grok_advisor.httpx.post", return_value=mock_resp) as mock_post:
        live = advisor.diagnose(summary, [], api_key_override="xai-test-key")
        assert live.provider == "xai-grok"
        assert "OP3" in live.analysis_markdown
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer xai-test-key"


def test_ingest_pending_samples_copies_and_deduplicates(tmp_path: Path):
    cfg = AppConfig()
    pending_feats = tmp_path / "data" / "pending" / "features"
    pending_feats.mkdir(parents=True)
    np.save(pending_feats / "sample_1.npy", np.zeros((48, 252), dtype=np.float32))
    with (tmp_path / "data" / "pending" / "pending_labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["source", "label", "reason", "t_sec", "saved_at", "file"])
        w.writerow(["demo", "pick_unit", "manual", 1.2, "2026-12-05T10:00:00", "sample_1.npy"])

    copied1, added1 = ingest_pending_samples(cfg, tmp_path, clean=False)
    assert (copied1, added1) == (1, 1)

    copied2, added2 = ingest_pending_samples(cfg, tmp_path, clean=True)
    assert (copied2, added2) == (0, 0)
    assert not (tmp_path / "data" / "pending").exists()
