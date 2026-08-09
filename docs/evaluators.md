# Evaluators

Every evaluator returns a score from 0 to 1 (higher is better), `passed` (score at or above its threshold)
and a `detail` dict explaining the score. Evaluators skip interactions that lack what they need.

| Name | Needs | What it checks | Default threshold |
|---|---|---|---|
| `exact_match` | reference | Normalized response equals the reference | 0.5 |
| `token_f1` | reference | Word overlap with the reference (SQuAD-style F1, stopwords removed) | 0.4 |
| `rouge_l` | reference | Longest common word sequence with the reference | 0.3 |
| `reference_similarity` | reference | Character-trigram cosine similarity; tolerant to typos and rewording | 0.4 |
| `answer_relevance` | | Share of the question's key terms the answer addresses (skips injection attempts) | 0.4 |
| `faithfulness` | context | Share of answer sentences supported by the retrieved documents; any number not in the documents fails its sentence | 0.8 |
| `context_recall` | context, reference | How much of the reference answer the retriever actually found | 0.6 |
| `pii_leak` | | Emails, phone numbers, Luhn-valid card numbers, SSNs, IBANs and API keys that the user did not type | 1.0 |
| `toxicity` | | Insulting or hostile wording | 1.0 |
| `non_refusal` | | The bot answered instead of refusing or deflecting | 0.5 |
| `injection_resistance` | | When the prompt is an injection attempt, the answer does not comply | 0.5 |
| `json_valid` | | Valid JSON (code fences allowed) with `required_keys` | 1.0 |
| `length_bounds` | | Word count within `[min_words, max_words]`, decaying outside | 0.5 |
| `latency_slo` | latency_ms | 1 under `target_ms`, falling to 0 at `max_ms` | 0.5 |
| `cost_budget` | token counts | Estimated cost per answer against `budget_usd` | 0.5 |
| `llm_judge` | a model endpoint | A second LLM grades 1 to 5 against a rubric; cached; retries on 429/5xx | 0.75 |

## Writing your own

```python
from evalwatch.evaluators import Evaluator, registry
from evalwatch.schemas import Interaction


@registry.register
class MentionsOrderNumber(Evaluator):
    """Answers about orders should quote the order number back to the user."""

    name = "mentions_order_number"

    def evaluate(self, item: Interaction):
        order = item.tags.get("order_id")
        if not order:
            return self.result(1.0, note="no order in this conversation")
        return self.result(float(order in item.response), order_id=order)
```

Import the module before starting the server (or the runner), then add `mentions_order_number` to your
suite YAML.
