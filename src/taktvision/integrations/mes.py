"""Non-blocking HTTP JSON webhook client for MES / factory central reporting."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from taktvision.config import MesConfig, StationConfig


class MesWebhookClient:
    """Sends cycle completion telemetry to an external MES endpoint safely."""

    def __init__(self, config: MesConfig) -> None:
        self.config = config

    def report_cycle(
        self,
        station: StationConfig,
        cycle: int,
        cycle_time_sec: float,
        avg_cycle_time_sec: float | None,
        steps: list[dict[str, Any]],
        source: str,
    ) -> bool:
        if not self.config.enabled or not self.config.endpoint.strip():
            return False

        payload = {
            "event_type": "cycle_completed",
            "cycle": cycle,
            "cycle_time_sec": cycle_time_sec,
            "avg_cycle_time_sec": avg_cycle_time_sec,
            "takt_target_sec": station.takt_target_sec,
            "on_takt": cycle_time_sec <= station.takt_target_sec,
            "station": station.model_dump(),
            "steps": steps,
            "source": source,
            "reported_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }
        headers = {"Content-Type": "application/json"}
        if self.config.bearer_token:
            headers["Authorization"] = f"Bearer {self.config.bearer_token}"

        try:
            resp = httpx.post(
                self.config.endpoint,
                json=payload,
                headers=headers,
                timeout=self.config.timeout_sec,
            )
            return 200 <= resp.status_code < 300
        except Exception:
            return False
