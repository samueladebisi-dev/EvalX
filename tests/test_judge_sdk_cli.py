from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from evalwatch import cli
from evalwatch.evaluators.judge import JudgeClient, JudgeError, LLMJudge, parse_verdict
from evalwatch.schemas import Interaction
from evalwatch.sdk import EvalWatch

# ------------------------------------------------------------------ judge


def test_parse_verdict():
    assert parse_verdict('Sure! {"score": 4, "reason": "ok"}').score == 4
    for bad in ("no json", '{"score": 9}', '{"reason": "x"}'):
        with pytest.raises(JudgeError):
            parse_verdict(bad)


def _openai_reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def test_judge_openai_compatible_with_retry_and_cache():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "0"})
        return _openai_reply('{"score": 5, "reason": "correct and grounded"}')

    client = JudgeClient(
        "openai_compatible",
        "judge-model",
        base_url="http://judge/v1",
        transport=httpx.MockTransport(handler),
        sleep=lambda s: None,
    )
    judge = LLMJudge(client=client)
    item = Interaction(prompt="q?", response="a.", reference="a.")
    r1, r2 = judge(item), judge(item)
    assert r1.score == 1.0 and r1.passed and r1.detail["cached"] is False
    assert r2.detail["cached"] is True
    assert len(calls) == 2  # one 429 + one success; second evaluation served from cache
    assert calls[-1]["temperature"] == 0


def test_judge_anthropic_format():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages" and request.headers["x-api-key"] == "k"
        return httpx.Response(
            200, json={"content": [{"type": "text", "text": '{"score": 2, "reason": "vague"}'}]}
        )

    client = JudgeClient("anthropic", "m", api_key="k", transport=httpx.MockTransport(handler))
    r = LLMJudge(client=client)(Interaction(prompt="q", response="a"))
    assert r.score == 0.25 and not r.passed


def test_judge_hard_error_raises():
    client = JudgeClient(
        "openai_compatible", "m", transport=httpx.MockTransport(lambda r: httpx.Response(400))
    )
    with pytest.raises(JudgeError):
        LLMJudge(client=client)(Interaction(prompt="q", response="a"))


def test_judge_needs_model(monkeypatch):
    monkeypatch.delenv("EVALWATCH_JUDGE_MODEL", raising=False)
    with pytest.raises(JudgeError):
        JudgeClient.from_env()
    with pytest.raises(ValueError):
        JudgeClient("nope", "m")


# ------------------------------------------------------------------ sdk


class _ASGITransport(httpx.BaseTransport):
    """Route the SDK's synchronous httpx calls into the FastAPI test client."""

    def __init__(self, tc: TestClient) -> None:
        self.tc = tc

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        r = self.tc.request(
            request.method, request.url.path, content=request.content, headers=dict(request.headers)
        )
        return httpx.Response(r.status_code, content=r.content)


def test_sdk_trace_decorator_end_to_end(client):
    ew = EvalWatch(
        "http://test", app="sdk-app", version="v9", transport=_ASGITransport(client), flush_interval=0.05
    )

    @ew.trace(model="medium-chat")
    def answer(question: str) -> dict:
        return {"response": "Refunds take 5 days.", "context": ["Refunds take 5 days."]}

    for _ in range(3):
        answer("How long do refunds take?")
    assert ew.flush(5)
    ew.close()
    assert ew.sent == 3 and ew.failed == 0
    summary = client.get("/api/v1/apps/sdk-app/summary").json()
    assert summary["operations"]["interactions"] == 3


def test_sdk_never_raises_on_server_failure():
    ew = EvalWatch(
        "http://down",
        app="a",
        version="1",
        flush_interval=0.05,
        transport=httpx.MockTransport(lambda r: httpx.Response(400)),
    )
    ew.log("q", "a")
    ew.log("q", "a", latency_ms=-5)  # invalid: counted as dropped, not raised
    assert ew.flush(5)
    ew.close()
    assert ew.failed == 1 and ew.dropped == 1


# ------------------------------------------------------------------ cli


def test_cli_end_to_end(tmp_path, capsys):
    db = f"sqlite:///{tmp_path / 'cli.db'}"
    data = tmp_path / "data.jsonl"
    assert (
        cli.main(
            ["--db", db, "demo", "--days", "3", "--per-day", "10", "--no-runs", "--write-dataset", str(data)]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "--db",
                db,
                "eval",
                str(data),
                "--target",
                "demo:v1.1",
                "--app",
                "acme-support",
                "--version",
                "v1.1",
                "--name",
                "base",
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "--db",
                db,
                "eval",
                str(data),
                "--target",
                "demo:v1.2",
                "--app",
                "acme-support",
                "--version",
                "v1.2",
                "--name",
                "cand",
            ]
        )
        == 0
    )
    assert cli.main(["--db", db, "compare", "base", "cand"]) == 0
    assert cli.main(["--db", db, "gate", "base", "base"]) == 0
    assert cli.main(["--db", db, "gate", "base", "cand"]) == 1
    assert cli.main(["--db", db, "alerts", "acme-support"]) == 0
    assert cli.main(["--db", db, "compare", "base", "missing"]) == 2
    assert cli.main(["evaluators"]) == 0
    out = capsys.readouterr().out
    assert "BLOCKED" in out and "PASSED" in out and "faithfulness" in out


def test_cli_score_file(tmp_path, capsys):
    f = tmp_path / "i.jsonl"
    f.write_text(Interaction(prompt="hi", response="hello there friend").model_dump_json() + "\n")
    assert cli.main(["--db", f"sqlite:///{tmp_path / 'x.db'}", "score", str(f)]) == 0
    assert "1 interactions" in capsys.readouterr().out
