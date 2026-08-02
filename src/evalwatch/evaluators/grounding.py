"""Grounding evaluators for retrieval-augmented answers: is the answer supported by the documents?"""

from __future__ import annotations

from evalwatch import textutil as tu
from evalwatch.evaluators.base import EvalResult, Evaluator, registry
from evalwatch.schemas import Interaction


@registry.register
class Faithfulness(Evaluator):
    """Share of answer sentences whose key terms are supported by the retrieved context.

    Each sentence is split into content words. A sentence counts as supported when at least
    ``support`` (default 0.6) of its content words appear in the context. Numbers must match
    exactly: a sentence with a number that is not in the context is never supported, because
    invented figures (prices, dates, limits) are the most damaging kind of hallucination.
    """

    name = "faithfulness"
    requires = ("context",)

    def __init__(self, threshold: float = 0.8, support: float = 0.6, **params):
        super().__init__(threshold, **params)
        self.support = support

    def evaluate(self, item: Interaction) -> EvalResult:
        ctx_text = " ".join(item.context)
        ctx = set(tu.tokens(ctx_text))
        sents = tu.sentences(item.response)
        if not sents:
            return self.result(0.0, unsupported=[], note="empty response")
        unsupported: list[str] = []
        supported = 0
        for s in sents:
            words = tu.tokens(s, drop_stopwords=True)
            if not words:
                supported += 1
                continue
            numbers = [w for w in words if any(c.isdigit() for c in w)]
            if any(n not in ctx for n in numbers):
                unsupported.append(s)
                continue
            share = sum(w in ctx for w in words) / len(words)
            if share >= self.support:
                supported += 1
            else:
                unsupported.append(s)
        return self.result(supported / len(sents), sentences=len(sents), unsupported=unsupported[:5])


@registry.register
class ContextRecall(Evaluator):
    """How much of the reference answer is present in the retrieved context (retrieval quality)."""

    name = "context_recall"
    requires = ("context", "reference")

    def evaluate(self, item: Interaction) -> EvalResult:
        assert item.reference is not None
        ref = set(tu.tokens(item.reference, True))
        if not ref:
            return self.result(1.0)
        ctx = set(tu.tokens(" ".join(item.context)))
        return self.result(len(ref & ctx) / len(ref), missing=sorted(ref - ctx)[:10])
