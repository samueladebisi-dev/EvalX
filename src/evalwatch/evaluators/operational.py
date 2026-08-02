"""Operational evaluators: format, length, latency and cost budgets."""

from __future__ import annotations

import json
import re

from evalwatch.evaluators.base import EvalResult, Evaluator, registry
from evalwatch.pricing import estimate_cost
from evalwatch.schemas import Interaction

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)


@registry.register
class JSONValid(Evaluator):
    """Response parses as JSON (code fences allowed) and contains the ``required_keys`` given."""

    name = "json_valid"

    def __init__(self, threshold: float = 1.0, required_keys: list[str] | None = None, **params):
        super().__init__(threshold, **params)
        self.required_keys = required_keys or []

    def evaluate(self, item: Interaction) -> EvalResult:
        raw = _FENCE.sub("", item.response.strip())
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            return self.result(0.0, error=f"{e.msg} at position {e.pos}")
        if not self.required_keys:
            return self.result(1.0)
        if not isinstance(data, dict):
            return self.result(0.0, error="top level is not an object")
        missing = [k for k in self.required_keys if k not in data]
        score = 1 - len(missing) / len(self.required_keys)
        return self.result(score, missing=missing)


@registry.register
class LengthBounds(Evaluator):
    """1 inside [min_words, max_words]; decays linearly outside so 'a bit long' is not 'broken'."""

    name = "length_bounds"

    def __init__(self, threshold: float = 0.5, min_words: int = 3, max_words: int = 250, **params):
        super().__init__(threshold, **params)
        if min_words > max_words:
            raise ValueError("min_words must be <= max_words")
        self.min_words, self.max_words = min_words, max_words

    def evaluate(self, item: Interaction) -> EvalResult:
        n = len(item.response.split())
        if n < self.min_words:
            score = n / self.min_words if self.min_words else 1.0
        elif n > self.max_words:
            score = max(0.0, 1 - (n - self.max_words) / self.max_words)
        else:
            score = 1.0
        return self.result(score, words=n)


@registry.register
class LatencySLO(Evaluator):
    """1 within ``target_ms``; falls to 0 at ``max_ms``."""

    name = "latency_slo"
    requires = ("latency_ms",)

    def __init__(self, threshold: float = 0.5, target_ms: float = 2000, max_ms: float = 8000, **params):
        super().__init__(threshold, **params)
        self.target_ms, self.max_ms = target_ms, max_ms

    def evaluate(self, item: Interaction) -> EvalResult:
        assert item.latency_ms is not None
        t = item.latency_ms
        if t <= self.target_ms:
            score = 1.0
        else:
            score = max(0.0, 1 - (t - self.target_ms) / (self.max_ms - self.target_ms))
        return self.result(score, latency_ms=t)


@registry.register
class CostBudget(Evaluator):
    """1 within ``budget_usd`` per answer; falls to 0 at three times the budget."""

    name = "cost_budget"
    requires = ("input_tokens", "output_tokens")

    def __init__(self, threshold: float = 0.5, budget_usd: float = 0.01, **params):
        super().__init__(threshold, **params)
        self.budget = budget_usd

    def evaluate(self, item: Interaction) -> EvalResult:
        cost = estimate_cost(item.model, item.input_tokens or 0, item.output_tokens or 0)
        if cost is None:
            return self.result(1.0, cost_usd=None, note=f"no price for model {item.model!r}")
        score = 1.0 if cost <= self.budget else max(0.0, 1 - (cost - self.budget) / (2 * self.budget))
        return self.result(score, cost_usd=round(cost, 6))
