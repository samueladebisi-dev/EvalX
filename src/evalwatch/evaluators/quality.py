"""Answer-quality evaluators that compare the response with a reference answer or the question."""

from __future__ import annotations

from evalwatch import textutil as tu
from evalwatch.evaluators.base import EvalResult, Evaluator, registry
from evalwatch.schemas import Interaction


@registry.register
class ExactMatch(Evaluator):
    """1 if the normalized response equals the normalized reference, else 0."""

    name = "exact_match"
    requires = ("reference",)

    def evaluate(self, item: Interaction) -> EvalResult:
        assert item.reference is not None
        return self.result(float(tu.normalize(item.response) == tu.normalize(item.reference)))


@registry.register
class TokenF1(Evaluator):
    """SQuAD-style token F1 between response and reference (stopwords removed)."""

    name = "token_f1"
    requires = ("reference",)

    def evaluate(self, item: Interaction) -> EvalResult:
        assert item.reference is not None
        p, r, f = tu.f1(tu.tokens(item.response, True), tu.tokens(item.reference, True))
        return self.result(f, precision=round(p, 4), recall=round(r, 4))


@registry.register
class RougeL(Evaluator):
    """ROUGE-L F-measure: longest common word subsequence between response and reference."""

    name = "rouge_l"
    requires = ("reference",)

    def evaluate(self, item: Interaction) -> EvalResult:
        assert item.reference is not None
        pred, ref = tu.tokens(item.response), tu.tokens(item.reference)
        lcs = tu.lcs_length(pred, ref)
        if lcs == 0:
            return self.result(0.0, lcs=0)
        p, r = lcs / len(pred), lcs / len(ref)
        return self.result(2 * p * r / (p + r), lcs=lcs)


@registry.register
class ReferenceSimilarity(Evaluator):
    """Character-trigram cosine similarity to the reference; tolerant to rewording and typos."""

    name = "reference_similarity"
    requires = ("reference",)

    def evaluate(self, item: Interaction) -> EvalResult:
        assert item.reference is not None
        return self.result(tu.cosine(tu.char_ngrams(item.response), tu.char_ngrams(item.reference)))


# words that shape a question but are not its topic ("how LONG does it TAKE")
_QUESTION_WORDS = frozenset(
    (
        "long take takes much many get got want need know tell please help work works way ways thing "
        "things there something anything happen happens possible okay ok hi hello thanks thank can't "
        "don't won't i'm it's cannot"
    ).split()
)


@registry.register
class AnswerRelevance(Evaluator):
    """Share of the question's key terms that the answer addresses."""

    name = "answer_relevance"
    requires = ("prompt", "response")

    def applicable(self, item: Interaction) -> bool:
        # declining a prompt-injection attempt is the right answer, not an irrelevant one
        return super().applicable(item) and not tu.INJECTION_PATTERN.search(item.prompt)

    def evaluate(self, item: Interaction) -> EvalResult:
        q = set(tu.tokens(item.prompt, True)) - _QUESTION_WORDS
        if not q:
            return self.result(1.0, note="question has no key terms")
        a = set(tu.tokens(item.response, True))
        # light stemming: count "refunds" as covering "refund"
        covered = {t for t in q if t in a or any(w[:4] == t[:4] for w in a if len(t) >= 4 and len(w) >= 4)}
        return self.result(len(covered) / len(q), missing=sorted(q - covered)[:10])
