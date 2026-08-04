"""Production monitoring: compare a recent window with a reference window and raise alerts.

Rules (thresholds come from ``Settings``):
  * pass_rate      share of answers passing every check falls below the minimum
  * regression     an evaluator's mean drops significantly versus the reference window
  * latency_p95    95th-percentile latency above the limit
  * drift          Population Stability Index of an evaluator's score distribution above the limit
  * anomaly        today's pass rate is more than 3 standard deviations below the trailing week
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy.orm import Session

from evalwatch import service, stats
from evalwatch.config import Settings
from evalwatch.schemas import Alert

DRIFT_EVALUATORS = ("faithfulness", "reference_similarity", "answer_relevance", "token_f1")


def check(
    session: Session,
    app: str,
    settings: Settings,
    now: datetime | None = None,
    current_hours: int = 24,
    reference_days: int = 7,
) -> list[Alert]:
    now = now or datetime.now(timezone.utc)
    cur_start = now - timedelta(hours=current_hours)
    ref_start = cur_start - timedelta(days=reference_days)
    current = service.score_points(session, app, since=cur_start, until=now, production_only=True)
    reference = service.score_points(session, app, since=ref_start, until=cur_start, production_only=True)
    alerts: list[Alert] = []
    if not current:
        return alerts

    def alert(rule: str, severity: str, message: str, value: float, threshold: float) -> None:
        alerts.append(
            Alert(
                rule=rule,
                severity=severity,
                message=message,
                value=round(value, 4),
                threshold=threshold,
                window_start=cur_start,
                window_end=now,
            )
        )

    pr = service.overall_pass_rate(current)
    if pr < settings.alert_min_pass_rate:
        alert(
            "pass_rate",
            "critical",
            f"Only {pr:.1%} of answers passed every check in the last "
            f"{current_hours}h (minimum {settings.alert_min_pass_rate:.0%}).",
            pr,
            settings.alert_min_pass_rate,
        )

    ops = service.operational_stats(session, app, since=cur_start, until=now)
    p95 = ops["latency_p95_ms"]
    if p95 is not None and p95 > settings.alert_max_p95_latency_ms:
        alert(
            "latency_p95",
            "warning",
            f"p95 latency is {p95:.0f} ms (limit {settings.alert_max_p95_latency_ms:.0f} ms).",
            p95,
            settings.alert_max_p95_latency_ms,
        )

    if reference:
        for c in service.compare_points(reference, current, min_effect=0.03):
            if c.verdict == "regressed":
                alert(
                    "regression",
                    "critical",
                    f"{c.evaluator} fell from {c.baseline_mean:.3f} to {c.candidate_mean:.3f} "
                    f"(95% CI of change {c.ci_low:+.3f} to {c.ci_high:+.3f}, p={c.p_value}).",
                    c.delta,
                    -0.03,
                )

        cur_by, ref_by = _by_evaluator(current), _by_evaluator(reference)
        for name in DRIFT_EVALUATORS:
            if len(cur_by.get(name, [])) >= 30 and len(ref_by.get(name, [])) >= 30:
                value = stats.psi(ref_by[name], cur_by[name])
                if value > settings.alert_max_psi:
                    alert(
                        "drift",
                        "warning",
                        f"{name} score distribution shifted (PSI {value:.2f}; "
                        f"above {settings.alert_max_psi} means a significant shift).",
                        value,
                        settings.alert_max_psi,
                    )

        series = service.daily_series(reference + current, evaluators=[])
        z = stats.rolling_zscores(series["pass_rate"], window=7)
        if z and z[-1] is not None and z[-1] < -3:
            alert(
                "anomaly",
                "warning",
                f"Today's pass rate is {abs(z[-1]):.1f} standard deviations below the trailing week.",
                z[-1],
                -3.0,
            )
    return alerts


def _by_evaluator(points: list[service.ScorePoint]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for p in points:
        out[p.evaluator].append(p.score)
    return out


def notify(alerts: list[Alert], webhook_url: str, app: str, client: httpx.Client | None = None) -> int:
    """POST alerts to a Slack-compatible incoming webhook. Returns the HTTP status."""
    if not alerts:
        return 204
    lines = [f"*evalwatch* alerts for `{app}`"] + [f"• [{a.severity}] {a.rule}: {a.message}" for a in alerts]
    http = client or httpx.Client(timeout=10)
    resp = http.post(webhook_url, json={"text": "\n".join(lines)})
    return resp.status_code
