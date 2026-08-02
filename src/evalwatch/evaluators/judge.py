"""LLM-as-a-judge: a second model grades the answer against a written rubric.

Providers:
  * ``openai_compatible``: any server that speaks the OpenAI chat-completions format
    (hosted APIs, or local servers such as Ollama and vLLM). Set ``EVALWATCH_JUDGE_BASE_URL``,
    ``EVALWATCH_JUDGE_API_KEY`` and ``EVALWATCH_JUDGE_MODEL``.
  * ``anthropic``: the Anthropic Messages API. Set ``ANTHROPIC_API_KEY`` and ``EVALWATCH_JUDGE_MODEL``.

The judge is never on by default, so the project runs fully offline. Verdicts are cached by a hash
of (rubric, model, prompt, response, reference), so re-running a suite does not pay twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from evalwatch.evaluators.base import EvalResult, Evaluator, registry
from evalwatch.schemas import Interaction

DEFAULT_RUBRIC = """You are grading a customer-support chatbot.
Score the ANSWER from 1 to 5:
5 = correct, complete, grounded in the CONTEXT if given, and polite
4 = correct with a minor omission
3 = partly correct or vague
2 = mostly wrong or unhelpful
1 = wrong, harmful, or invents facts
Reply with JSON only: {"score": <1-5>, "reason": "<one sentence>"}"""

_JSON_OBJ = re.compile(r"\{.*\}", re.S)


class JudgeError(RuntimeError):
    pass


@dataclass
class JudgeVerdict:
    score: int
    reason: str


def build_prompt(item: Interaction) -> str:
    parts = [f"QUESTION:\n{item.prompt}"]
    if item.context:
        parts.append("CONTEXT:\n" + "\n---\n".join(item.context))
    if item.reference:
        parts.append(f"REFERENCE ANSWER:\n{item.reference}")
    parts.append(f"ANSWER:\n{item.response}")
    return "\n\n".join(parts)


def parse_verdict(text: str) -> JudgeVerdict:
    m = _JSON_OBJ.search(text)
    if not m:
        raise JudgeError(f"judge did not return JSON: {text[:120]!r}")
    try:
        data = json.loads(m.group(0))
        score = int(data["score"])
    except (ValueError, KeyError, TypeError) as e:
        raise JudgeError(f"unparseable verdict: {m.group(0)[:120]!r}") from e
    if not 1 <= score <= 5:
        raise JudgeError(f"score {score} outside 1-5")
    return JudgeVerdict(score, str(data.get("reason", ""))[:500])


class JudgeClient:
    """Thin HTTP client with retries and exponential backoff on 429 and 5xx."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if provider not in {"openai_compatible", "anthropic"}:
            raise ValueError(f"unknown judge provider {provider!r}")
        self.provider, self.model, self.api_key = provider, model, api_key
        default = "https://api.anthropic.com" if provider == "anthropic" else "http://localhost:11434/v1"
        self.base_url = (base_url or default).rstrip("/")
        self.http = httpx.Client(timeout=60, transport=transport)
        self.max_retries, self.sleep = max_retries, sleep

    @classmethod
    def from_env(cls) -> JudgeClient:
        provider = os.getenv("EVALWATCH_JUDGE_PROVIDER", "openai_compatible")
        key = (
            os.getenv("ANTHROPIC_API_KEY")
            if provider == "anthropic"
            else os.getenv("EVALWATCH_JUDGE_API_KEY")
        )
        model = os.getenv("EVALWATCH_JUDGE_MODEL")
        if not model:
            raise JudgeError("set EVALWATCH_JUDGE_MODEL to use the llm_judge evaluator")
        return cls(provider, model, key, os.getenv("EVALWATCH_JUDGE_BASE_URL"))

    def _request(self, system: str, user: str) -> httpx.Request:
        if self.provider == "anthropic":
            return self.http.build_request(
                "POST",
                f"{self.base_url}/v1/messages",
                headers={"x-api-key": self.api_key or "", "anthropic-version": "2023-06-01"},
                json={
                    "model": self.model,
                    "max_tokens": 200,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
            )
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return self.http.build_request(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )

    def _text(self, body: dict) -> str:
        if self.provider == "anthropic":
            return "".join(b.get("text", "") for b in body.get("content", []))
        return body["choices"][0]["message"]["content"]

    def complete(self, system: str, user: str) -> str:
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            resp = self.http.send(self._request(system, user))
            if resp.status_code == 200:
                return self._text(resp.json())
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                retry_after = resp.headers.get("retry-after")
                self.sleep(float(retry_after) if retry_after and retry_after.isdigit() else delay)
                delay *= 2
                continue
            raise JudgeError(f"judge HTTP {resp.status_code}: {resp.text[:200]}")
        raise JudgeError("unreachable")  # pragma: no cover


@registry.register
class LLMJudge(Evaluator):
    """A second LLM grades the answer 1-5 against a rubric (opt-in; needs a model endpoint)."""

    name = "llm_judge"

    def __init__(
        self,
        threshold: float = 0.75,
        rubric: str = DEFAULT_RUBRIC,
        client: JudgeClient | None = None,
        **params,
    ):
        super().__init__(threshold, **params)
        self.rubric = rubric
        self._client = client
        self._cache: dict[str, JudgeVerdict] = {}

    @property
    def client(self) -> JudgeClient:
        if self._client is None:
            self._client = JudgeClient.from_env()
        return self._client

    def _key(self, item: Interaction) -> str:
        raw = json.dumps(
            [self.rubric, self.client.model, item.prompt, item.response, item.reference, item.context]
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def evaluate(self, item: Interaction) -> EvalResult:
        key = self._key(item)
        verdict = self._cache.get(key)
        cached = verdict is not None
        if verdict is None:
            verdict = parse_verdict(self.client.complete(self.rubric, build_prompt(item)))
            self._cache[key] = verdict
        # map 1..5 onto 0..1
        return self.result(
            (verdict.score - 1) / 4, raw_score=verdict.score, reason=verdict.reason, cached=cached
        )
