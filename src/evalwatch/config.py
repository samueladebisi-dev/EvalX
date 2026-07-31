"""Runtime settings, read from environment variables (12-factor style)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv("EVALWATCH_DATABASE_URL", "sqlite:///./evalwatch.db")
    )
    api_key: str | None = field(default_factory=lambda: os.getenv("EVALWATCH_API_KEY") or None)
    suite_file: str | None = field(default_factory=lambda: os.getenv("EVALWATCH_SUITE_FILE") or None)
    # alerting defaults, overridable per deployment
    alert_min_pass_rate: float = field(default_factory=lambda: _float("EVALWATCH_ALERT_MIN_PASS_RATE", 0.75))
    alert_max_p95_latency_ms: float = field(
        default_factory=lambda: _float("EVALWATCH_ALERT_MAX_P95_MS", 4000)
    )
    alert_max_psi: float = field(default_factory=lambda: _float("EVALWATCH_ALERT_MAX_PSI", 0.25))


def get_settings() -> Settings:
    return Settings()
