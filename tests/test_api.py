"""End-to-end FastAPI REST & WebSocket integration tests."""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from taktvision.web.server import create_app


def test_dashboard_rest_and_websocket_lifecycle(tmp_path: Path):
    app = create_app(config_path=tmp_path / "config.yaml", base_dir=tmp_path, auto_start_demo=False)

    with TestClient(app) as client:
        # Root serves HTML dashboard
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "TAKTVISION" in r_index.text

        # Health & state
        assert client.get("/api/health").json()["status"] == "ok"
        cfg = client.get("/api/config").json()
        assert len(cfg["steps"]) == 4

        # Dynamic N-step config update (change to 3 steps)
        cfg["steps"] = cfg["steps"][:3]
        cfg["station"]["takt_target_sec"] = 9.5
        r_put = client.put("/api/config", json=cfg)
        assert r_put.status_code == 200
        assert len(client.get("/api/config").json()["steps"]) == 3

        # Start demo stream & receive live telemetry over WebSocket
        assert client.post("/api/control/start", json={"source": "demo"}).json()["running"] is True
        time.sleep(0.25)

        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["running"] is True
            assert msg["is_demo"] is True
            assert len(msg["steps"]) == 3
            assert len(msg["hands"]) == 2

        # Live threshold update + manual hard-negative marking + Grok offline diagnose + HTML report
        assert client.post("/api/control/threshold", json={"confidence_threshold": 0.55}).json()["confidence_threshold"] == 0.55
        mark = client.post("/api/control/mark-sample")
        assert mark.status_code == 200
        assert mark.json()["ok"] is True

        diag = client.post("/api/diagnose", json={})
        assert diag.status_code == 200
        assert diag.json()["provider"] in ("local-heuristic", "xai-grok")

        rep = client.get("/api/report")
        assert rep.status_code == 200
        assert "TaktVision" in rep.text

        assert client.post("/api/control/stop").json()["running"] is False
