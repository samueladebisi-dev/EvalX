"""Evaluator contract and registry.

An evaluator looks at one interaction and returns a score between 0 and 1 (higher is better),
a pass/fail decision and a small detail dict that explains the score. Evaluators that cannot
judge an interaction (for example, no reference answer) return ``None`` and are skipped.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from evalwatch.schemas import Interaction


@dataclass(frozen=True)
class EvalResult:
    evaluator: str
    score: float
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"{self.evaluator}: score {self.score} is outside [0, 1]")


class Evaluator(ABC):
    """Base class. Subclasses set ``name`` and implement ``evaluate``."""

    name: str = "base"
    #: what the evaluator needs from an interaction, used for documentation and skipping
    requires: tuple[str, ...] = ()

    def __init__(self, threshold: float = 0.5, **params: Any) -> None:
        self.threshold = threshold
        self.params = params

    def applicable(self, item: Interaction) -> bool:
        for attr in self.requires:
            value = getattr(item, attr)
            if value is None or value == [] or value == "":
                return False
        return True

    def __call__(self, item: Interaction) -> EvalResult | None:
        if not self.applicable(item):
            return None
        return self.evaluate(item)

    @abstractmethod
    def evaluate(self, item: Interaction) -> EvalResult: ...

    def result(self, score: float, **detail: Any) -> EvalResult:
        score = min(1.0, max(0.0, float(score)))
        return EvalResult(self.name, round(score, 4), score >= self.threshold, detail)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(threshold={self.threshold})"


class Registry:
    """Name -> evaluator class, so suites can be described in YAML and over the API."""

    def __init__(self) -> None:
        self._items: dict[str, type[Evaluator]] = {}

    def register(self, cls: type[Evaluator]) -> type[Evaluator]:
        if cls.name in self._items:
            raise ValueError(f"evaluator {cls.name!r} is already registered")
        self._items[cls.name] = cls
        return cls

    def create(self, name: str, **kwargs: Any) -> Evaluator:
        try:
            return self._items[name](**kwargs)
        except KeyError:
            raise KeyError(f"unknown evaluator {name!r}; known: {', '.join(sorted(self._items))}") from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": n, "requires": list(c.requires), "doc": (c.__doc__ or "").strip().splitlines()[0]}
            for n, c in sorted(self._items.items())
        ]


registry = Registry()


def build_suite(spec: Iterable[str | dict[str, Any]]) -> list[Evaluator]:
    """Build evaluators from names or ``{"name": ..., "threshold": ..., **params}`` dicts."""
    suite: list[Evaluator] = []
    for entry in spec:
        if isinstance(entry, str):
            suite.append(registry.create(entry))
        else:
            entry = dict(entry)
            suite.append(registry.create(entry.pop("name"), **entry))
    return suite


def run_suite(
    item: Interaction, suite: Iterable[Callable[[Interaction], EvalResult | None]]
) -> list[EvalResult]:
    results = []
    for evaluator in suite:
        r = evaluator(item)
        if r is not None:
            results.append(r)
    return results
