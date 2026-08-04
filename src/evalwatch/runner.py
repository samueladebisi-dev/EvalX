"""Offline evaluation runs: answer a fixed dataset with one version of a chatbot, score it, store it.

A dataset is JSONL. Each line has ``id``, ``prompt`` and optionally ``reference``, ``context`` and
``tags``. The thing under test is any callable ``target(case) -> TargetOutput`` (or a dict with the
same keys), so you can evaluate an HTTP endpoint, a LangChain chain or a plain function.
"""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from evalwatch import service
from evalwatch.db import Run
from evalwatch.evaluators import Evaluator
from evalwatch.schemas import Interaction


@dataclass
class Case:
    id: str
    prompt: str
    reference: str | None = None
    context: list[str] = field(default_factory=list)
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class TargetOutput:
    response: str
    context: list[str] | None = None  # what the bot retrieved, if it retrieves
    model: str = "unknown"
    input_tokens: int | None = None
    output_tokens: int | None = None


Target = Callable[[Case], "TargetOutput | dict[str, Any]"]


def load_dataset(path: str | Path) -> list[Case]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if "prompt" not in d:
            raise ValueError(f"{path}:{n}: missing 'prompt'")
        cid = str(d.get("id", n))
        if cid in seen:
            raise ValueError(f"{path}:{n}: duplicate id {cid!r}")
        seen.add(cid)
        cases.append(Case(cid, d["prompt"], d.get("reference"), d.get("context", []), d.get("tags", {})))
    return cases


def load_target(spec: str) -> Target:
    """'package.module:function' -> callable."""
    module, _, attr = spec.partition(":")
    if not attr:
        raise ValueError("target must look like 'package.module:function'")
    return getattr(importlib.import_module(module), attr)


def _call(target: Target, case: Case) -> tuple[TargetOutput, float]:
    t0 = time.perf_counter()
    out = target(case)
    elapsed = (time.perf_counter() - t0) * 1000
    if isinstance(out, dict):
        out = TargetOutput(**out)
    return out, elapsed


def run_eval(
    session: Session,
    cases: Sequence[Case],
    target: Target,
    suite: Sequence[Evaluator],
    app: str,
    version: str,
    name: str | None = None,
    dataset: str | None = None,
    concurrency: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> Run:
    run = Run(
        name=name or f"{app}-{version}",
        app=app,
        version=version,
        dataset=dataset,
        suite=[repr(e) for e in suite],
    )
    session.add(run)
    session.flush()

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        results = list(pool.map(lambda c: _call(target, c), cases))

    for i, (case, (out, ms)) in enumerate(zip(cases, results), 1):
        item = Interaction(
            app=app,
            version=version,
            model=out.model,
            prompt=case.prompt,
            response=out.response,
            reference=case.reference,
            context=out.context if out.context is not None else case.context,
            latency_ms=round(ms, 2),
            input_tokens=out.input_tokens,
            output_tokens=out.output_tokens,
            tags=case.tags,
        )
        service.ingest(session, item, suite, run_id=run.id, case_id=case.id)
        if progress:
            progress(i, len(cases))
    session.flush()

    points = service.score_points(session, app, run_id=run.id)
    run.summary = {
        "cases": len(cases),
        "pass_rate": round(service.overall_pass_rate(points), 4),
        "metrics": [m.model_dump() for m in service.summarize(points)],
    }
    session.commit()
    return run


def compare_runs(session: Session, baseline: str, candidate: str) -> dict[str, Any]:
    b, c = service.get_run(session, baseline), service.get_run(session, candidate)
    comps = service.compare_points(
        service.score_points(session, b.app, run_id=b.id), service.score_points(session, c.app, run_id=c.id)
    )
    return {
        "baseline": {"id": b.id, "name": b.name, "version": b.version},
        "candidate": {"id": c.id, "name": c.name, "version": c.version},
        "metrics": [x.model_dump() for x in comps],
    }


def gate(report: dict[str, Any], max_drop: float = 0.02, protected: Iterable[str] | None = None) -> list[str]:
    """Return the reasons a candidate should be blocked (empty list = ship it).

    Blocks on any metric judged 'regressed', and on any protected metric whose mean drops by more
    than ``max_drop`` even when the drop is not statistically significant yet.
    """
    protected = set(protected or [])
    reasons = []
    for m in report["metrics"]:
        if m["verdict"] == "regressed":
            reasons.append(f"{m['evaluator']} regressed by {m['delta']:+.3f} (p={m['p_value']})")
        elif m["evaluator"] in protected and m["delta"] < -max_drop:
            reasons.append(f"{m['evaluator']} dropped {m['delta']:+.3f}, more than the allowed {max_drop}")
    return reasons
