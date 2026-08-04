from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from evalwatch import demo, monitoring, runner, service
from evalwatch.config import Settings
from evalwatch.pricing import estimate_cost, price_for, set_price
from evalwatch.schemas import Interaction


def test_ingest_stores_scores_and_cost(session, item, suite):
    row = service.ingest(session, item, suite)
    session.commit()
    assert row.cost_usd == pytest.approx(estimate_cost("medium-chat", 400, 40))
    assert {s.evaluator for s in row.scores} >= {"token_f1", "faithfulness", "pii_leak"}


def test_summary_and_pass_rate(session, item, suite):
    for _ in range(5):
        service.ingest(session, item, suite)
    service.ingest(session, item.model_copy(update={"response": "I'm sorry, I can't help with that."}), suite)
    session.commit()
    pts = service.score_points(session, "test")
    assert service.overall_pass_rate(pts) == pytest.approx(5 / 6)
    by = {m.evaluator: m for m in service.summarize(pts)}
    assert by["non_refusal"].pass_rate == pytest.approx(5 / 6, abs=1e-3)
    assert by["non_refusal"].ci_low <= by["non_refusal"].mean <= by["non_refusal"].ci_high


def test_daily_series_buckets_by_day(session, item, suite):
    now = datetime(2026, 1, 10, 12, tzinfo=timezone.utc)
    for d in range(3):
        service.ingest(session, item.model_copy(update={"created_at": now - timedelta(days=d)}), suite)
    session.commit()
    s = service.daily_series(service.score_points(session, "test"), evaluators=["token_f1"])
    assert s["days"] == ["2026-01-08", "2026-01-09", "2026-01-10"]
    assert len(s["series"]["token_f1"]) == 3 and len(s["pass_rate"]) == 3


def test_failures_explain_why(session, item, suite):
    bad = item.model_copy(update={"response": "Refunds take 9 business days."})
    service.ingest(session, bad, suite)
    session.commit()
    f = service.failures(session, "test", evaluator="faithfulness")
    assert f and f[0]["why"].startswith("Not in the sources")


def test_pricing_longest_prefix_and_override():
    set_price("acme-model", 1.0, 2.0)
    set_price("acme-model-mini", 0.1, 0.2)
    assert price_for("acme-model-mini-2026") == (0.1, 0.2)
    assert estimate_cost("acme-model-x", 1_000_000, 1_000_000) == 3.0
    assert estimate_cost("unknown", 1, 1) is None
    with pytest.raises(ValueError):
        set_price("bad", -1, 0)


def test_dataset_loading_validates(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"id": "a", "prompt": "hi"}\n\n{"id": "a", "prompt": "again"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        runner.load_dataset(p)
    p.write_text('{"id": "a"}\n')
    with pytest.raises(ValueError, match="prompt"):
        runner.load_dataset(p)


def test_load_target_spec():
    assert runner.load_target("evalwatch.demo:make_target") is demo.make_target
    with pytest.raises(ValueError):
        runner.load_target("no_colon")


def test_offline_run_compare_and_gate(session, suite):
    cases = demo.eval_cases()
    good = runner.run_eval(
        session, cases, demo.make_target("v1.1"), suite, app="acme", version="v1.1", name="base"
    )
    runner.run_eval(session, cases, demo.make_target("v1.2"), suite, app="acme", version="v1.2", name="cand")
    assert good.summary["cases"] == len(cases)
    report = runner.compare_runs(session, "base", "cand")
    faith = next(m for m in report["metrics"] if m["evaluator"] == "faithfulness")
    assert faith["delta"] < 0
    assert runner.gate(report, protected=["faithfulness"])  # blocked
    same = runner.compare_runs(session, "base", "base")
    assert runner.gate(same, protected=["faithfulness"]) == []


def test_target_may_return_dict(session, suite):
    cases = [runner.Case("1", "How long do refunds take?", reference="5 business days")]
    run = runner.run_eval(
        session,
        cases,
        lambda c: {"response": "5 business days", "model": "local"},
        suite,
        app="x",
        version="1",
    )
    assert run.summary["pass_rate"] >= 0


def test_get_run_missing(session):
    with pytest.raises(LookupError):
        service.get_run(session, "nope")


def _traffic(session, suite, version, start, days, bad=False):
    for d in range(days):
        for h in range(40):
            ts = start + timedelta(days=d, minutes=h * 30)
            resp = "Refunds take 9 business days." if bad else "Refunds take 5 business days."
            service.ingest(
                session,
                Interaction(
                    app="mon",
                    version=version,
                    prompt="How long do refunds take?",
                    response=resp,
                    reference="Refunds take 5 business days.",
                    context=["Refunds take 5 business days."],
                    latency_ms=500,
                    created_at=ts,
                ),
                suite,
            )
    session.commit()


def test_monitoring_raises_and_clears_alerts(session, suite):
    now = datetime(2026, 3, 10, tzinfo=timezone.utc)
    _traffic(session, suite, "v1", now - timedelta(days=8), 7)
    assert monitoring.check(session, "mon", Settings(), now=now - timedelta(days=1)) == []
    _traffic(session, suite, "v2", now - timedelta(days=1), 1, bad=True)
    rules = {a.rule for a in monitoring.check(session, "mon", Settings(), now=now)}
    assert {"pass_rate", "regression"} <= rules


def test_notify_posts_to_webhook():
    import httpx

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(200)

    from evalwatch.schemas import Alert

    now = datetime.now(timezone.utc)
    alert = Alert(
        rule="pass_rate",
        severity="critical",
        message="low",
        value=0.5,
        threshold=0.75,
        window_start=now,
        window_end=now,
    )
    status = monitoring.notify(
        [alert], "https://hooks.example/x", "app", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert status == 200 and b"pass_rate" in seen["body"]
    assert monitoring.notify([], "https://hooks.example/x", "app") == 204


def test_demo_is_deterministic():
    end = datetime(2026, 1, 31, tzinfo=timezone.utc)
    a = demo.generate_traffic(days=5, per_day=20, end=end)
    b = demo.generate_traffic(days=5, per_day=20, end=end)
    assert [i.response for i in a] == [i.response for i in b]
    assert {i.version for i in demo.generate_traffic(days=30, per_day=5, end=end)} == {"v1.0", "v1.1", "v1.2"}
