"""End-to-end FastAPI REST & WebSocket integration tests."""

import re
import time
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

from taktvision.web.server import create_app


def test_dashboard_static_assets_and_controls(tmp_path: Path):
    """The HTML, JS and stylesheet must be served together, even outside the source tree."""
    ids = set()
    scripts = set()
    styles = set()

    class DashboardParser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if "id" in attributes:
                element_id = attributes["id"]
                assert element_id not in ids
                ids.add(element_id)
            if tag == "script":
                scripts.add(attributes.get("src"))
            if tag == "link" and attributes.get("rel") == "stylesheet":
                styles.add(attributes.get("href"))

    with TestClient(create_app(base_dir=tmp_path)) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        DashboardParser().feed(page.text)
        assert "/static/app.js" in scripts
        assert "/static/styles.css" in styles
        script = client.get("/static/app.js")
        style = client.get("/static/styles.css")
        assert script.status_code == style.status_code == 200
        assert "javascript" in script.headers["content-type"]
        assert style.headers["content-type"].startswith("text/css")
        assert "demoCanvas" in script.text and ".viewport-stage" in style.text
        # Every element read by the client must exist before it handles its first frame.
        required = set(re.findall(r'\bel\("([^"]+)"\)', script.text))
        assert {"demoCanvas", "btnStart", "stepsGrid", "ctChartWrap"} <= required
        assert not required - ids


def test_dashboard_rest_and_websocket_lifecycle(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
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
        assert diag.json()["provider"] == "local-heuristic"

        rep = client.get("/api/report")
        assert rep.status_code == 200
        assert "TaktVision" in rep.text

        assert client.post("/api/control/stop").json()["running"] is False
