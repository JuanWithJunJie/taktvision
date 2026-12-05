"""xAI Grok powered manufacturing bottleneck & Takt Time diagnostics (with offline fallback)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from taktvision.config import GrokConfig


@dataclass
class DiagnosticReport:
    provider: str  # "xai-grok" | "local-heuristic"
    model: str
    generated_at: str
    headline: str
    bottleneck_step: str | None
    analysis_markdown: str
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GrokLineAdvisor:
    """Analyzes SOP cycle metrics & anomalies using xAI Grok API (or local Lean heuristic)."""

    def __init__(self, config: GrokConfig) -> None:
        self.config = config

    def diagnose(
        self,
        summary: dict[str, Any],
        recent_events: list[dict[str, Any]],
        api_key_override: str | None = None,
    ) -> DiagnosticReport:
        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        api_key = (api_key_override or os.getenv(self.config.api_key_env, "")).strip()

        if self.config.enabled and api_key:
            try:
                return self._call_grok(summary, recent_events, api_key, now_iso)
            except Exception as exc:
                fallback = self._local_heuristic(summary, recent_events, now_iso)
                fallback.analysis_markdown += (
                    f"\n\n> *Note: Live xAI Grok API call fell back to local Lean analyzer ({type(exc).__name__}).*"
                )
                return fallback

        return self._local_heuristic(summary, recent_events, now_iso)

    def _call_grok(
        self,
        summary: dict[str, Any],
        recent_events: list[dict[str, Any]],
        api_key: str,
        now_iso: str,
    ) -> DiagnosticReport:
        system_prompt = (
            "You are a senior Lean Manufacturing & Industrial Vision engineer analyzing real-time "
            "SOP action-recognition telemetry from TaktVision. Respond in concise, structured "
            f"{self.config.language} Markdown. Identify: (1) Takt Time status vs target, "
            "(2) the primary bottleneck operation, (3) root-cause hypotheses for slow/timeout steps, "
            "and (4) 3 concrete, actionable workstation or model-training improvements."
        )
        compact_payload = {
            "station": summary.get("station"),
            "completed_cycles": summary.get("completed_cycles"),
            "takt_target_sec": summary.get("takt_target_sec"),
            "avg_ct_sec": summary.get("avg_ct_sec"),
            "takt_adherence_pct": summary.get("takt_adherence_pct"),
            "pass_rate_pct": summary.get("pass_rate_pct"),
            "slow_steps": summary.get("slow_steps"),
            "timeout_steps": summary.get("timeout_steps"),
            "step_breakdown": summary.get("step_breakdown"),
            "recent_anomalies": [
                e for e in recent_events if e.get("quality") in {"slow", "timeout", "over_takt"}
            ][:10],
        }

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        resp = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.config.model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": "Analyze this workstation telemetry snapshot:\n"
                        + json.dumps(compact_payload, ensure_ascii=False, indent=2),
                    },
                ],
            },
            timeout=self.config.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()
        bottleneck = self._find_bottleneck_name(summary)
        return DiagnosticReport(
            provider="xai-grok",
            model=self.config.model,
            generated_at=now_iso,
            headline=f"Grok ({self.config.model}) 工位节拍与瓶颈诊断",
            bottleneck_step=bottleneck,
            analysis_markdown=content,
            recommendations=[],
        )

    @staticmethod
    def _find_bottleneck_name(summary: dict[str, Any]) -> str | None:
        steps = summary.get("step_breakdown") or []
        scored = []
        for s in steps:
            avg_d = s.get("avg_duration_sec") or 0.0
            timeouts = s.get("timeout_count") or 0
            target = s.get("target_sec") or 0.0
            overrun = max(0.0, avg_d - target) if target else 0.0
            score = avg_d + timeouts * 3.0 + overrun * 2.0
            if avg_d > 0 or timeouts > 0:
                scored.append((score, f"{s['code']} · {s['display_name']}"))
        if not scored:
            return None
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    def _local_heuristic(
        self,
        summary: dict[str, Any],
        recent_events: list[dict[str, Any]],
        now_iso: str,
    ) -> DiagnosticReport:
        del recent_events
        avg_ct = summary.get("avg_ct_sec")
        takt = summary.get("takt_target_sec", 12.0)
        adherence = summary.get("takt_adherence_pct", 100.0)
        pass_rate = summary.get("pass_rate_pct", 100.0)
        slow_cnt = summary.get("slow_steps", 0)
        timeout_cnt = summary.get("timeout_steps", 0)
        cycles = summary.get("completed_cycles", 0)
        bottleneck = self._find_bottleneck_name(summary)

        recs: list[str] = []
        if cycles == 0:
            headline = "等待完成首个完整周期以生成节拍基准"
            md = (
                "当前尚未累积完整生产周期，系统已处于实时监测状态。\n\n"
                "- 建议保持运行至少 **2～3 个周期**，以建立稳定的单步均值与 CT 趋势基线。\n"
                "- 配置环境变量 `XAI_API_KEY` 后，可一键切换至 **xAI Grok** 云端深度诊断。"
            )
            recs.append("先完成 2~3 个完整周期以建立工位节拍基线。")
        else:
            delta = round(avg_ct - takt, 2) if avg_ct is not None else 0.0
            status_tag = "达标" if (avg_ct is not None and avg_ct <= takt) else f"超出节拍 +{delta:.2f}s"
            headline = f"平均 CT {avg_ct:.2f}s（目标 {takt:.1f}s · {status_tag}）"

            lines = [
                f"**节拍评估**：已完成 **{cycles}** 个周期，平均 CT **{avg_ct:.2f}s**，Takt 达标率 **{adherence:.1f}%**，步骤合格率 **{pass_rate:.1f}%**。",
            ]
            if bottleneck:
                lines.append(f"**首要瓶颈工序**：`{bottleneck}`（综合耗时与超时权重最高）。")
            if timeout_cnt > 0:
                recs.append(
                    f"检测到 {timeout_cnt} 次超时跳过：请核查料位/照明遮挡，并用 `taktvision ingest` 将自动沉淀的困难样本回灌重训。"
                )
            if slow_cnt > 0:
                recs.append(
                    f"检测到 {slow_cnt} 次偏慢步骤：建议优化瓶颈工步的物料摆放半径与夹具定位，减少无效手部往返。"
                )
            if avg_ct is not None and avg_ct > takt:
                recs.append(
                    f"当前平均 CT 超出 Takt 目标 {delta:.2f}s：可将瓶颈步拆解微动作或微调确认帧数 `confirm_frames` 降低延迟。"
                )
            if not recs:
                recs.append("当前工位节拍与步骤稳定性良好，建议持续记录跨班次数据并导出 HTML 报表对比多工位差异。")

            lines.append("\n**改善建议**：")
            for r in recs:
                lines.append(f"- {r}")
            lines.append(
                "\n> *本地精益诊断模式（未检测到 `XAI_API_KEY`）。设置 `XAI_API_KEY` 后将自动调用 xAI Grok 进行深度根因推理。*"
            )
            md = "\n".join(lines)

        return DiagnosticReport(
            provider="local-heuristic",
            model="lean-rules-v1",
            generated_at=now_iso,
            headline=headline,
            bottleneck_step=bottleneck,
            analysis_markdown=md,
            recommendations=recs,
        )
