"""HTTP API and dashboard (FastAPI)."""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from evalwatch import __version__, monitoring, runner, service
from evalwatch.config import Settings, get_settings
from evalwatch.db import InteractionRow, Run, init_db
from evalwatch.evaluators import registry
from evalwatch.schemas import (
    Alert,
    Comparison,
    IngestResponse,
    Interaction,
    InteractionOut,
    MetricSummary,
    ScoreOut,
)

HERE = Path(__file__).parent
MAX_BATCH = 500


# ---------------------------------------------------------------------- dependencies


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.sessionmaker() as session:
        yield session


def require_key(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = request.app.state.settings.api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")


DB = Annotated[Session, Depends(get_db)]
Days = Annotated[int, Query(ge=1, le=365)]
auth = require_key


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="evalwatch",
        version=__version__,
        description="Evaluation and monitoring for LLM-powered chatbots.",
    )
    app.state.settings = settings
    app.state.sessionmaker = init_db(settings.database_url)
    app.state.suite = service.load_suite(settings.suite_file)
    templates = Jinja2Templates(directory=str(HERE / "templates"))
    app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")

    def since(days: int) -> datetime:
        return datetime.now(timezone.utc) - timedelta(days=days)

    # ------------------------------------------------------------------ API

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/v1/evaluators", tags=["meta"])
    def list_evaluators() -> list[dict[str, Any]]:
        active = {e.name for e in app.state.suite}
        return [{**d, "active": d["name"] in active} for d in registry.describe()]

    @app.post(
        "/api/v1/interactions",
        response_model=list[IngestResponse],
        status_code=201,
        dependencies=[Depends(auth)],
        tags=["ingest"],
    )
    def ingest(items: Interaction | list[Interaction], session: DB) -> list[IngestResponse]:
        """Score and store one interaction or a batch (up to 500)."""
        batch = items if isinstance(items, list) else [items]
        if len(batch) > MAX_BATCH:
            raise HTTPException(413, f"batch too large (max {MAX_BATCH})")
        rows = [service.ingest(session, it, app.state.suite) for it in batch]
        session.commit()
        return [
            IngestResponse(
                id=r.id,
                cost_usd=r.cost_usd,
                scores=[
                    ScoreOut(evaluator=s.evaluator, score=s.score, passed=s.passed, detail=s.detail)
                    for s in r.scores
                ],
            )
            for r in rows
        ]

    @app.get(
        "/api/v1/interactions/{interaction_id}",
        response_model=InteractionOut,
        dependencies=[Depends(auth)],
        tags=["query"],
    )
    def get_interaction(interaction_id: str, session: DB) -> InteractionOut:
        row = session.get(InteractionRow, interaction_id)
        if row is None:
            raise HTTPException(404, "interaction not found")
        return InteractionOut(
            id=row.id,
            app=row.app,
            version=row.version,
            model=row.model,
            prompt=row.prompt,
            response=row.response,
            reference=row.reference,
            context=row.context,
            latency_ms=row.latency_ms,
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens,
            tags=row.tags,
            created_at=row.created_at,
            cost_usd=row.cost_usd,
            scores=[
                ScoreOut(evaluator=s.evaluator, score=s.score, passed=s.passed, detail=s.detail)
                for s in row.scores
            ],
        )

    @app.get("/api/v1/apps", dependencies=[Depends(auth)], tags=["query"])
    def list_apps(session: DB) -> list[str]:
        return service.apps(session)

    @app.get("/api/v1/apps/{app_name}/summary", dependencies=[Depends(auth)], tags=["query"])
    def summary(app_name: str, session: DB, days: Days = 7, version: str | None = None) -> dict[str, Any]:
        pts = service.score_points(
            session, app_name, version=version, since=since(days), production_only=True
        )
        return {
            "app": app_name,
            "days": days,
            "version": version,
            "pass_rate": round(service.overall_pass_rate(pts), 4) if pts else None,
            "operations": service.operational_stats(session, app_name, since=since(days), version=version),
            "metrics": [m.model_dump() for m in service.summarize(pts)],
        }

    @app.get("/api/v1/apps/{app_name}/timeseries", dependencies=[Depends(auth)], tags=["query"])
    def timeseries(app_name: str, session: DB, days: Days = 30) -> dict[str, Any]:
        return service.daily_series(
            service.score_points(session, app_name, since=since(days), production_only=True)
        )

    @app.get("/api/v1/apps/{app_name}/versions", dependencies=[Depends(auth)], tags=["query"])
    def list_versions(app_name: str, session: DB) -> list[dict[str, Any]]:
        return service.versions(session, app_name)

    @app.get(
        "/api/v1/apps/{app_name}/compare",
        response_model=list[Comparison],
        dependencies=[Depends(auth)],
        tags=["query"],
    )
    def compare(
        app_name: str, baseline: str, candidate: str, session: DB, days: Days = 30
    ) -> list[Comparison]:
        b = service.score_points(session, app_name, version=baseline, since=since(days), production_only=True)
        c = service.score_points(
            session, app_name, version=candidate, since=since(days), production_only=True
        )
        if not b or not c:
            raise HTTPException(404, "no data for one of the versions in this window")
        return service.compare_points(b, c)

    @app.get("/api/v1/apps/{app_name}/failures", dependencies=[Depends(auth)], tags=["query"])
    def list_failures(
        app_name: str,
        session: DB,
        evaluator: str | None = None,
        version: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
    ) -> list[dict[str, Any]]:
        return service.failures(session, app_name, evaluator, version, limit)

    @app.get(
        "/api/v1/apps/{app_name}/alerts",
        response_model=list[Alert],
        dependencies=[Depends(auth)],
        tags=["monitoring"],
    )
    def alerts(app_name: str, session: DB) -> list[Alert]:
        return monitoring.check(session, app_name, settings)

    @app.get("/api/v1/runs", dependencies=[Depends(auth)], tags=["runs"])
    def list_runs(session: DB) -> list[dict[str, Any]]:
        runs = session.scalars(select(Run).order_by(Run.created_at.desc())).all()
        return [
            {
                "id": r.id,
                "name": r.name,
                "app": r.app,
                "version": r.version,
                "dataset": r.dataset,
                "created_at": r.created_at,
                "summary": r.summary,
            }
            for r in runs
        ]

    @app.get("/api/v1/runs/compare", dependencies=[Depends(auth)], tags=["runs"])
    def compare_runs(baseline: str, candidate: str, session: DB) -> dict[str, Any]:
        try:
            return runner.compare_runs(session, baseline, candidate)
        except LookupError as e:
            raise HTTPException(404, str(e)) from e

    # ------------------------------------------------------------------ dashboard

    @app.get("/", include_in_schema=False)
    def home(request: Request, session: DB):
        names = service.apps(session)
        if not names:
            return templates.TemplateResponse(
                request=request, name="empty.html", context={"version": __version__}
            )
        return RedirectResponse(f"/apps/{names[0]}")

    @app.get("/apps/{app_name}", response_class=HTMLResponse, include_in_schema=False)
    def dashboard(request: Request, app_name: str, session: DB, days: Days = 30):
        start = since(days)
        prod = service.score_points(session, app_name, since=start, production_only=True)
        last7 = [p for p in prod if p.created_at >= since(7)]
        vers = service.versions(session, app_name)
        comparison: list[Comparison] = []
        if len(vers) >= 2:
            b = [p for p in prod if p.version == vers[-2]["version"]]
            c = [p for p in prod if p.version == vers[-1]["version"]]
            if b and c:
                comparison = service.compare_points(b, c)
        runs = session.scalars(select(Run).where(Run.app == app_name).order_by(Run.created_at.desc())).all()
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "app_name": app_name,
                "apps": service.apps(session),
                "days": days,
                "pass_rate": service.overall_pass_rate(last7) if last7 else None,
                "ops": service.operational_stats(session, app_name, since=since(7)),
                "metrics": service.summarize(last7),
                "series": service.daily_series(
                    prod,
                    evaluators=["faithfulness", "answer_relevance", "token_f1", "pii_leak", "latency_slo"],
                ),
                "versions": vers,
                "comparison": comparison,
                "alerts": monitoring.check(session, app_name, settings),
                "failures": service.failures(session, app_name, limit=12),
                "runs": runs,
                "version": __version__,
            },
        )

    return app


# summary types re-exported for type checkers
__all__ = ["create_app", "MetricSummary"]
