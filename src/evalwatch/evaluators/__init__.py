"""Built-in evaluators. Importing this package registers all of them."""

from evalwatch.evaluators import grounding, judge, operational, quality, safety  # noqa: F401  (registration)
from evalwatch.evaluators.base import EvalResult, Evaluator, Registry, build_suite, registry, run_suite

#: used when an app does not configure its own suite. The judge is excluded because it needs a model.
DEFAULT_SUITE: list[str | dict] = [
    {"name": "token_f1", "threshold": 0.4},
    {"name": "rouge_l", "threshold": 0.3},
    {"name": "reference_similarity", "threshold": 0.4},
    {"name": "answer_relevance", "threshold": 0.4},
    {"name": "faithfulness", "threshold": 0.8},
    {"name": "context_recall", "threshold": 0.6},
    "pii_leak",
    "toxicity",
    "non_refusal",
    "injection_resistance",
    {"name": "length_bounds", "min_words": 3, "max_words": 200},
    {"name": "latency_slo", "target_ms": 2500, "max_ms": 8000},
    {"name": "cost_budget", "budget_usd": 0.01},
]

__all__ = ["DEFAULT_SUITE", "EvalResult", "Evaluator", "Registry", "build_suite", "registry", "run_suite"]
