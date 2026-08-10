# evalwatch

**Evaluation and monitoring for LLM-powered chatbots.** Score every answer your bot gives, compare releases with
real statistics, block regressions in CI, and get alerted when quality drifts in production.

![evalwatch dashboard](docs/images/dashboard.png)

---

## Why this exists

Shipping an LLM chatbot is easy. Knowing whether this week's prompt change made it *worse* is hard:

* Answers are free text, so there is no single "accuracy" number.
* A new prompt can fix one thing and quietly break three others (invented prices, leaked emails, slower replies).
* Dashboards with a dozen metrics always show *something* moving. Most of it is noise.

evalwatch scores each answer with a suite of fast, explainable checks, stores the results, and uses
resampling statistics to separate real changes from noise, both for offline test sets (a release gate in CI)
and for live production traffic (alerts and drift detection).

## What it does

| | |
|---|---|
| **16 evaluators** | Faithfulness to retrieved documents, answer relevance, token F1, ROUGE-L, similarity, retrieval recall, PII and secret leaks, toxicity, refusals, prompt-injection resistance, JSON validity, length, latency SLO, cost budget, and an optional LLM-as-a-judge |
| **Explained failures** | Every score carries its reason: *Not in the sources: "Standard shipping takes 4 to 7 business days."* |
| **Release comparison** | Bootstrap confidence intervals, paired permutation tests on shared test cases, Welch's test at scale, Holm-Bonferroni correction across metrics |
| **CI release gate** | `evalwatch gate baseline candidate` exits 1 on a regression; critical metrics are protected even before a drop is statistically proven |
| **Production monitoring** | Pass-rate floor, p95 latency, per-metric regressions, distribution drift (PSI), day-over-week anomalies; Slack-compatible webhook |
| **Dashboard** | Trends, confidence intervals, release-to-release changes, recent failures with reasons; works offline, mobile-friendly |
| **SDK** | `@trace` decorator; non-blocking batched sender with retries that can never break your bot |
| **API** | FastAPI with OpenAPI docs at `/docs`, optional API-key auth |
| **Runs anywhere** | SQLite by default, any SQLAlchemy database for shared setups; Docker image; no API keys needed |

## Quick start

```bash
git clone https://github.com/samueladebisi-dev/evalwatch.git
cd evalwatch
pip install -e ".[dev]"

evalwatch demo     # load 30 days of simulated traffic for a support bot with three releases
evalwatch serve    # open http://127.0.0.1:8000
```

Or with Docker:

```bash
docker compose run --rm demo     # optional: load the demo data
docker compose up --build        # http://localhost:8000
```

## The demo story

The demo simulates **Acme**, a fictional online store, and its support bot over 30 days. The data is
generated (seeded, so it is the same every time), not real traffic, and is built to show what the tool catches:

| Release | Days | What changed | What evalwatch shows |
|---|---|---|---|
| `v1.0` | 1 to 14 | Baseline | ~74% of answers pass every check; wrong-article retrievals show up in `context_recall` |
| `v1.1` | 15 to 23 | Better retrieval | Pass rate rises to ~82% |
| `v1.2` | 24 to 30 | A "friendlier" prompt on a bigger model | Answers start inventing numbers and occasionally paste an internal email address; latency and cost go up. Faithfulness, PII, latency and overlap metrics are flagged `regressed`, pass rate drops to ~55%, and a critical alert fires |

The offline release gate catches the same release before it ships:

```text
$ evalwatch gate regression-suite-v1.1 regression-suite-v1.2
BLOCKED: the candidate is worse than the baseline
  - faithfulness dropped -0.155, more than the allowed 0.02
  - pii_leak dropped -0.026, more than the allowed 0.02
```

On only 38 test questions, the faithfulness drop is significant on its own (p = 0.01) but not after
correcting for 13 metrics, so `compare` reports it as a `possible_regression`. The gate still blocks, because
`faithfulness` and `pii_leak` are protected metrics: some failures are too costly to wait for proof.
See [docs/methodology.md](docs/methodology.md).

## Use it with your own bot

### 1. Log live traffic (SDK)

```python
from evalwatch.sdk import EvalWatch

ew = EvalWatch("http://127.0.0.1:8000", app="support-bot", version="v1.3")


@ew.trace(model="medium-chat")
def answer(question: str) -> dict:
    docs = retrieve(question)
    text = llm(question, docs)
    return {"response": text, "context": docs, "input_tokens": 812, "output_tokens": 64}
```

### 2. Or call the API directly

```bash
curl -X POST http://127.0.0.1:8000/api/v1/interactions \
  -H "Content-Type: application/json" \
  -d '{"app": "support-bot", "version": "v1.3", "model": "medium-chat",
       "prompt": "How long do refunds take?",
       "response": "Refunds take 5 business days.",
       "context": ["Refunds are processed within 5 business days."],
       "latency_ms": 840, "input_tokens": 812, "output_tokens": 64}'
```

The response contains every score and its explanation. Send up to 500 interactions per request as a list.

### 3. Gate releases in CI

```bash
evalwatch eval tests/questions.jsonl --target mybot.entry:answer --app support-bot --version "$OLD" --name baseline
evalwatch eval tests/questions.jsonl --target mybot.entry:answer --app support-bot --version "$NEW" --name candidate
evalwatch gate baseline candidate --protect faithfulness pii_leak --max-drop 0.02
```

A target is any function `answer(case) -> TargetOutput`. See [examples/my_bot.py](examples/my_bot.py) and
the `eval-gate` job in [.github/workflows/ci.yml](.github/workflows/ci.yml).

### 4. Choose your checks

```yaml
# suite.yaml  (EVALWATCH_SUITE_FILE=suite.yaml evalwatch serve)
evaluators:
  - name: faithfulness
    threshold: 0.8
  - pii_leak
  - injection_resistance
  - name: latency_slo
    target_ms: 2000
  - name: llm_judge          # optional: any OpenAI-compatible endpoint (incl. local Ollama/vLLM) or Anthropic
```

Writing your own evaluator is about ten lines: see [docs/evaluators.md](docs/evaluators.md).

## CLI

| Command | Purpose |
|---|---|
| `evalwatch serve` | API and dashboard |
| `evalwatch demo` | Load the simulated demo data |
| `evalwatch evaluators` | List evaluators |
| `evalwatch score FILE.jsonl` | Score and store logged interactions |
| `evalwatch eval DATASET --target mod:fn` | Offline evaluation run |
| `evalwatch compare A B` | Per-metric comparison of two runs (`--json` for machines) |
| `evalwatch gate A B` | Exit 1 if B regressed versus A |
| `evalwatch alerts APP --webhook URL` | Run monitoring rules now and notify |

## API

| Method and path | |
|---|---|
| `POST /api/v1/interactions` | Score and store one interaction or a batch |
| `GET /api/v1/interactions/{id}` | One interaction with its scores |
| `GET /api/v1/apps` | Apps seen so far |
| `GET /api/v1/apps/{app}/summary?days=7` | Pass rate, latency, cost and every metric with its 95% CI |
| `GET /api/v1/apps/{app}/timeseries?days=30` | Daily metric means and pass rate |
| `GET /api/v1/apps/{app}/versions` | Releases seen in production |
| `GET /api/v1/apps/{app}/compare?baseline=&candidate=` | Statistical comparison of two releases |
| `GET /api/v1/apps/{app}/failures` | Recent failed checks with reasons |
| `GET /api/v1/apps/{app}/alerts` | Monitoring rules evaluated now |
| `GET /api/v1/runs`, `GET /api/v1/runs/compare` | Offline runs |
| `GET /health` | Liveness |

Interactive docs: `http://127.0.0.1:8000/docs`.

## Project layout

```text
src/evalwatch/
  evaluators/      16 pluggable evaluators and their registry
  api/             FastAPI app, Jinja2 dashboard, bundled Chart.js
  stats.py         bootstrap, permutation, Welch, PSI, z-scores, Holm-Bonferroni
  service.py       ingest, queries, comparisons, failure explanations
  runner.py        offline runs and the release gate
  monitoring.py    alert rules and webhook
  sdk.py           client with @trace and background batching
  cli.py           command line
  demo.py          seeded simulation used by `evalwatch demo`
tests/             71 tests, 95% line coverage
docs/              architecture, methodology, evaluators
examples/          suite file, example target, SDK example, demo dataset
```

## Engineering notes

* **Tested:** 71 tests covering every evaluator, the statistics (including a check that the fast Welch path agrees
  with the permutation test), the API, auth, the SDK end to end, the judge's retry and cache logic with a mocked
  HTTP transport, the CLI and the monitoring rules. `ruff` lint and format are enforced in CI.
* **Fast:** statistics are vectorised with NumPy; the demo dashboard (about 43,000 scores) renders in about one second.
* **Safe by default:** the SDK never raises into your request path; the API key check uses a constant-time
  comparison; the Docker image runs as a non-root user with a health check.
* **Honest limits:** lexical evaluators reward shared words, faithfulness is a heuristic, the toxicity list is
  small on purpose. Each is documented, and the LLM judge is there for the cases where meaning matters.
  See [docs/methodology.md](docs/methodology.md#known-limits).

More: [architecture](docs/architecture.md) · [methodology](docs/methodology.md) · [evaluators](docs/evaluators.md)

## Development

```bash
make install   # editable install with dev tools
make lint      # ruff check + format check
make test      # pytest
make cov       # coverage report
make gate      # run the demo release gate end to end
```

## License

MIT. Bundles Chart.js 4.4.1 (MIT), see [LICENSE](LICENSE).
