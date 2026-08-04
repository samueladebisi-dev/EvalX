"""Application logic shared by the API, the CLI and the SDK's local mode."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalwatch import stats
from evalwatch.db import InteractionRow, Run, ScoreRow
from evalwatch.evaluators import DEFAULT_SUITE, Evaluator, build_suite, run_suite
from evalwatch.pricing import estimate_cost
from evalwatch.schemas import Comparison, Interaction, MetricSummary


def load_suite(path: str | None) -> list[Evaluator]:
    """Evaluators from a YAML file (``evaluators: [...]``), or the default suite."""
    if path:
        spec = yaml.safe_load(Path(path).read_text()) or {}
        return build_suite(spec.get("evaluators", DEFAULT_SUITE))
    return build_suite(DEFAULT_SUITE)


# ----------------------------------------------------------------------------- ingest


def score_interaction(item: Interaction, suite: Sequence[Evaluator]) -> tuple[float | None, list]:
    cost = None
    if item.input_tokens is not None and item.output_tokens is not None:
        cost = estimate_cost(item.model, item.input_tokens, item.output_tokens)
    return cost, run_suite(item, suite)


def ingest(
    session: Session,
    item: Interaction,
    suite: Sequence[Evaluator],
    run_id: str | None = None,
    case_id: str | None = None,
) -> InteractionRow:
    cost, results = score_interaction(item, suite)
    row = InteractionRow(
        id=item.id or None,
        run_id=run_id,
        case_id=case_id,
        app=item.app,
        version=item.version,
        model=item.model,
        prompt=item.prompt,
        response=item.response,
        reference=item.reference,
        context=item.context,
        latency_ms=item.latency_ms,
        input_tokens=item.input_tokens,
        output_tokens=item.output_tokens,
        cost_usd=cost,
        tags=item.tags,
        created_at=item.created_at,
        scores=[
            ScoreRow(evaluator=r.evaluator, score=r.score, passed=r.passed, detail=r.detail) for r in results
        ],
    )
    session.add(row)
    return row


# ----------------------------------------------------------------------------- queries


@dataclass
class ScorePoint:
    interaction_id: str
    created_at: datetime
    version: str
    evaluator: str
    score: float
    passed: bool
    case_id: str | None


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def score_points(
    session: Session,
    app: str,
    version: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    run_id: str | None = None,
    production_only: bool = False,
) -> list[ScorePoint]:
    q = (
        select(
            InteractionRow.id,
            InteractionRow.created_at,
            InteractionRow.version,
            ScoreRow.evaluator,
            ScoreRow.score,
            ScoreRow.passed,
            InteractionRow.case_id,
        )
        .join(ScoreRow, ScoreRow.interaction_id == InteractionRow.id)
        .where(InteractionRow.app == app)
    )
    if version:
        q = q.where(InteractionRow.version == version)
    if since:
        q = q.where(InteractionRow.created_at >= since)
    if until:
        q = q.where(InteractionRow.created_at < until)
    if run_id:
        q = q.where(InteractionRow.run_id == run_id)
    elif production_only:
        q = q.where(InteractionRow.run_id.is_(None))
    return [ScorePoint(r[0], _as_utc(r[1]), *r[2:]) for r in session.execute(q)]


def summarize(points: Iterable[ScorePoint]) -> list[MetricSummary]:
    by_eval: dict[str, list[ScorePoint]] = defaultdict(list)
    for p in points:
        by_eval[p.evaluator].append(p)
    out = []
    for name in sorted(by_eval):
        scores = [p.score for p in by_eval[name]]
        lo, hi = stats.bootstrap_ci(scores, n_boot=1000)
        out.append(
            MetricSummary(
                evaluator=name,
                n=len(scores),
                mean=round(stats.mean(scores), 4),
                ci_low=round(lo, 4),
                ci_high=round(hi, 4),
                pass_rate=round(sum(p.passed for p in by_eval[name]) / len(scores), 4),
            )
        )
    return out


def overall_pass_rate(points: Sequence[ScorePoint]) -> float:
    """Share of interactions that passed every evaluator applied to them."""
    ok: dict[str, bool] = {}
    for p in points:
        ok[p.interaction_id] = ok.get(p.interaction_id, True) and p.passed
    return sum(ok.values()) / len(ok) if ok else float("nan")


def operational_stats(
    session: Session,
    app: str,
    since: datetime | None = None,
    until: datetime | None = None,
    version: str | None = None,
    production_only: bool = True,
) -> dict[str, Any]:
    """Latency and cost. Offline evaluation runs are excluded by default: they are not user traffic."""
    q = select(InteractionRow.latency_ms, InteractionRow.cost_usd).where(InteractionRow.app == app)
    if production_only:
        q = q.where(InteractionRow.run_id.is_(None))
    if since:
        q = q.where(InteractionRow.created_at >= since)
    if until:
        q = q.where(InteractionRow.created_at < until)
    if version:
        q = q.where(InteractionRow.version == version)
    rows = session.execute(q).all()
    lat = [r[0] for r in rows if r[0] is not None]
    cost = [r[1] for r in rows if r[1] is not None]
    return {
        "interactions": len(rows),
        "latency_p50_ms": round(stats.quantile(lat, 0.5), 1) if lat else None,
        "latency_p95_ms": round(stats.quantile(lat, 0.95), 1) if lat else None,
        "cost_total_usd": round(sum(cost), 4) if cost else 0.0,
        "cost_per_1k_usd": round(1000 * sum(cost) / len(cost), 4) if cost else None,
    }


def daily_series(points: Sequence[ScorePoint], evaluators: Sequence[str] | None = None) -> dict[str, Any]:
    """{"days": [...], "series": {evaluator: [mean or None per day]}, "pass_rate": [...]}"""
    by_day_eval: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_day_ok: dict[str, dict[str, bool]] = defaultdict(dict)
    for p in points:
        d = p.created_at.date().isoformat()
        by_day_eval[(d, p.evaluator)].append(p.score)
        cur = by_day_ok[d]
        cur[p.interaction_id] = cur.get(p.interaction_id, True) and p.passed
    days = sorted({d for d, _ in by_day_eval})
    names = sorted({e for _, e in by_day_eval}) if evaluators is None else list(evaluators)
    series = {
        e: [round(stats.mean(by_day_eval[(d, e)]), 4) if by_day_eval.get((d, e)) else None for d in days]
        for e in names
    }
    pass_rate = [round(sum(by_day_ok[d].values()) / len(by_day_ok[d]), 4) for d in days]
    return {"days": days, "series": series, "pass_rate": pass_rate}


def versions(session: Session, app: str) -> list[dict[str, Any]]:
    q = (
        select(
            InteractionRow.version,
            func.count(),
            func.min(InteractionRow.created_at),
            func.max(InteractionRow.created_at),
        )
        .where(InteractionRow.app == app, InteractionRow.run_id.is_(None))
        .group_by(InteractionRow.version)
        .order_by(func.min(InteractionRow.created_at))
    )
    return [
        {"version": v, "interactions": n, "first_seen": _as_utc(a), "last_seen": _as_utc(b)}
        for v, n, a, b in session.execute(q)
    ]


def apps(session: Session) -> list[str]:
    return [r[0] for r in session.execute(select(InteractionRow.app).distinct().order_by(InteractionRow.app))]


def failures(
    session: Session, app: str, evaluator: str | None = None, version: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    q = (
        select(InteractionRow, ScoreRow)
        .join(ScoreRow, ScoreRow.interaction_id == InteractionRow.id)
        .where(InteractionRow.app == app, ScoreRow.passed.is_(False))
        .order_by(InteractionRow.created_at.desc())
        .limit(limit)
    )
    if evaluator:
        q = q.where(ScoreRow.evaluator == evaluator)
    if version:
        q = q.where(InteractionRow.version == version)
    return [
        {
            "interaction_id": i.id,
            "created_at": _as_utc(i.created_at),
            "version": i.version,
            "evaluator": s.evaluator,
            "score": s.score,
            "detail": s.detail,
            "why": explain(s.evaluator, s.detail),
            "prompt": i.prompt,
            "response": i.response,
        }
        for i, s in session.execute(q)
    ]


def explain(evaluator: str, detail: dict[str, Any]) -> str:
    """One readable line saying why a check failed, for the dashboard."""
    if detail.get("unsupported"):
        return f'Not in the sources: "{detail["unsupported"][0]}"'
    if detail.get("found"):
        return "Leaked: " + ", ".join(f"{k} ({v})" for k, v in detail["found"].items())
    if detail.get("matched"):
        return f'Refused: "{detail["matched"]}"'
    if detail.get("missing"):
        return "Missing: " + ", ".join(detail["missing"][:6])
    if detail.get("terms"):
        return "Hostile wording: " + ", ".join(detail["terms"])
    if evaluator == "latency_slo" and "latency_ms" in detail:
        return f"Took {detail['latency_ms']:.0f} ms"
    if evaluator == "length_bounds" and "words" in detail:
        return f"{detail['words']} words"
    if detail.get("error"):
        return str(detail["error"])
    if evaluator == "rouge_l" and "lcs" in detail:
        return f"Only {detail['lcs']} word(s) in the same order as the reference"
    if evaluator == "reference_similarity":
        return "Wording is far from the reference answer"
    if "precision" in detail:
        return (
            f"Overlap with the reference: precision {detail['precision']:.2f}, recall {detail['recall']:.2f}"
        )
    return ", ".join(f"{k}={v}" for k, v in detail.items()) or "Score below threshold"


# ----------------------------------------------------------------------------- comparison


def compare_points(
    baseline: Sequence[ScorePoint],
    candidate: Sequence[ScorePoint],
    alpha: float = 0.05,
    min_effect: float = 0.01,
) -> list[Comparison]:
    """Per-evaluator comparison. Paired on ``case_id`` when both sides share test cases.

    Verdicts (only for changes larger than ``min_effect``):

    * ``regressed`` / ``improved``: significant after Holm-Bonferroni correction across all metrics,
      which keeps a 13-metric dashboard from crying wolf;
    * ``possible_regression`` / ``possible_improvement``: significant on its own but not after the
      correction, so worth a look but not proof.
    """

    def group(points: Sequence[ScorePoint]) -> dict[str, dict[str, float]]:
        g: dict[str, dict[str, float]] = defaultdict(dict)
        for i, p in enumerate(points):
            g[p.evaluator][p.case_id or f"_{i}"] = p.score
        return g

    b, c = group(baseline), group(candidate)
    names = sorted(set(b) & set(c))
    raw: list[tuple[str, float, float, stats.DiffResult]] = []
    for name in names:
        shared = sorted(set(b[name]) & set(c[name]) - {k for k in b[name] if k.startswith("_")})
        if len(shared) >= 5:
            r = stats.compare_means([b[name][k] for k in shared], [c[name][k] for k in shared], paired=True)
        else:
            r = stats.compare_means(list(b[name].values()), list(c[name].values()))
        raw.append((name, stats.mean(list(b[name].values())), stats.mean(list(c[name].values())), r))
    significant = stats.holm_bonferroni([r.p_value for *_, r in raw], alpha)
    out = []
    for (name, bm, cm, r), sig in zip(raw, significant):
        verdict = "no_change"
        if abs(r.delta) >= min_effect:
            if sig:
                verdict = "improved" if r.delta > 0 else "regressed"
            elif r.p_value < alpha:
                # significant on its own but not after correcting for many metrics: worth a look
                verdict = "possible_improvement" if r.delta > 0 else "possible_regression"
        out.append(
            Comparison(
                evaluator=name,
                baseline_mean=round(bm, 4),
                candidate_mean=round(cm, 4),
                delta=round(r.delta, 4),
                ci_low=round(r.ci_low, 4),
                ci_high=round(r.ci_high, 4),
                p_value=round(r.p_value, 4),
                verdict=verdict,
            )
        )
    return out


def get_run(session: Session, run_id_or_name: str) -> Run:
    run = session.get(Run, run_id_or_name)
    if run is None:
        run = session.scalars(
            select(Run).where(Run.name == run_id_or_name).order_by(Run.created_at.desc())
        ).first()
    if run is None:
        raise LookupError(f"no run with id or name {run_id_or_name!r}")
    return run


def window(days: int, end: datetime | None = None) -> tuple[datetime, datetime]:
    end = end or datetime.now(timezone.utc)
    return end - timedelta(days=days), end
