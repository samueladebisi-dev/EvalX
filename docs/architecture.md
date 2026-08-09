# Architecture

```mermaid
flowchart LR
    subgraph Your system
        BOT[Chatbot] -- "SDK: @trace / log()" --> Q[(in-process queue)]
        DS[Test dataset JSONL] --> R[Offline runner]
        BOT -. "target(case)" .-> R
    end

    Q -- "batched HTTP POST" --> API
    R --> SVC

    subgraph evalwatch
        API[FastAPI: /api/v1] --> SVC[Service layer]
        SVC --> EV[Evaluator suite]
        EV --> SVC
        SVC --> DB[(SQLAlchemy: SQLite / PostgreSQL)]
        DB --> AN[Statistics: bootstrap, permutation, Welch, PSI, Holm]
        AN --> DASH[Dashboard]
        AN --> MON[Monitoring rules]
        AN --> GATE[CLI release gate]
        MON --> HOOK[Slack-compatible webhook]
    end
```

## Two ways data comes in

| | Production traffic | Offline evaluation run |
|---|---|---|
| Source | Real user questions, via the SDK or `POST /api/v1/interactions` | A fixed JSONL test set answered by one version of the bot |
| Reference answer | Usually not available | Usually available |
| Stored with | `run_id = NULL` | `run_id` and a stable `case_id` |
| Comparison | Unpaired (different users ask different things) | **Paired** on `case_id` (same questions, two versions) |
| Used for | Trends, alerts, drift | Release gates in CI |

Keeping both in one store means the dashboard can show "what the test set said" next to "what users actually saw".

## Modules

| Module | Responsibility |
|---|---|
| `schemas.py` | Pydantic contracts shared by the API, SDK, runner and storage |
| `evaluators/` | Pluggable scorers. Each returns a score in [0, 1], pass/fail and an explanation |
| `service.py` | Ingest, queries, summaries, version comparison, failure explanations |
| `stats.py` | Bootstrap CIs, permutation and Welch tests, PSI, rolling z-scores, Holm-Bonferroni |
| `runner.py` | Offline runs over a dataset, run comparison, the release gate |
| `monitoring.py` | Alert rules over a recent window versus a reference window; webhook notifier |
| `db.py` | SQLAlchemy 2.0 models and engine setup |
| `api/` | FastAPI app, Jinja2 dashboard, Chart.js (bundled, works offline) |
| `sdk.py` | Non-blocking client with batching, retries and a `@trace` decorator |
| `cli.py` | `serve`, `demo`, `eval`, `compare`, `gate`, `alerts`, `score`, `evaluators` |
| `demo.py` | Seeded simulation of a support bot across three releases |

## Design decisions

**Evaluators are cheap by default.** Every built-in evaluator except the LLM judge runs in microseconds with no
network and no model download. That makes it affordable to score 100% of traffic, not a sample. The LLM judge
is opt-in for the cases where meaning matters more than wording, and its verdicts are cached by content hash.

**Scores are explained, not just numbers.** Each result carries a `detail` dict (the unsupported sentence, the
leaked data type, the missing key terms). The dashboard turns it into one readable line, because a failing
metric is only useful if someone can see *why* in a few seconds.

**Statistics before alarms.** A 13-metric dashboard will show some metric moving every day by chance. Changes
are only called "regressed" when they are significant after Holm-Bonferroni correction *and* larger than a
minimum effect size. See [methodology.md](methodology.md).

**The SDK can never hurt the chatbot.** Logging is a non-blocking queue drained by a background thread.
Network errors, server errors and invalid fields are counted (`sent`, `failed`, `dropped`), never raised into
the request path.

**Portable storage.** SQLite with WAL mode for a single node; any SQLAlchemy URL (for example PostgreSQL) for a
shared deployment. Aggregations run in Python over indexed queries, which is fine into the hundreds of
thousands of interactions; beyond that the next step is pre-computed daily rollups.

## Scaling path

1. PostgreSQL instead of SQLite, several API replicas behind a load balancer.
2. Move scoring off the request path: the API writes raw interactions to a queue, workers score them.
3. Daily rollup tables per (app, version, evaluator) so dashboards never scan raw scores.
4. Sample the LLM judge (for example 5% of traffic, 100% of failures from the cheap evaluators).
