"""External integrations: MES webhooks, xAI Grok line diagnostics, and HTML reports."""

from taktvision.integrations.grok_advisor import DiagnosticReport, GrokLineAdvisor
from taktvision.integrations.mes import MesWebhookClient
from taktvision.integrations.report import generate_production_report, render_report_html

__all__ = [
    "DiagnosticReport",
    "GrokLineAdvisor",
    "MesWebhookClient",
    "generate_production_report",
    "render_report_html",
]
