<div align="center">

<h1>EvalX</h1>

<p><strong>Measure every answer. Catch regressions before they reach users.</strong></p>

<p>An evaluation and monitoring platform for AI chatbots. EvalX checks answer quality, compares chatbot versions, blocks risky releases, and watches live traffic for problems.</p>

<p>
  <a href="https://github.com/samueladebisi-dev/evalx/actions/workflows/ci.yml"><img src="https://github.com/samueladebisi-dev/evalx/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License">
</p>

<p>
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/evaluators.md">Evaluators</a> ·
  <a href="docs/methodology.md">Statistics and methodology</a> ·
  <a href="#api-overview">API reference</a>
</p>

</div>

![EvalX dashboard](docs/images/dashboard.png)

---

## What is EvalX?

EvalX helps developers check whether an AI chatbot is giving good answers, and whether it stays good after an update.

Think of it as a **quality-check system for AI chatbots**. Before you release a new version, EvalX tests its answers. After release, it keeps checking real interactions for signs that quality is getting worse.

It can check things such as:

- Is the answer supported by the information the chatbot was given?
- Does the answer respond to the user's question?
- Did the chatbot expose an email address or other sensitive information?
- Has the chatbot become slower or more expensive?
- Did a new prompt or model make answers worse than the previous version?

EvalX records the results, explains failed checks, compares versions, and helps teams stop risky updates before users are affected.

## Why does it matter?

AI chatbots do not always give the same answer to the same question. A small change to a prompt, model, or search system can improve one answer while breaking another.

For example, a new chatbot version might sound friendlier but start inventing delivery times, revealing private information, or taking twice as long to respond. Without testing and monitoring, those problems are hard to notice.

EvalX gives developers a repeatable way to spot those changes instead of relying on guesswork.

## How it works

1. **Collect answers.** Connect a chatbot with the Python SDK or API, or run a saved set of test questions against it.
2. **Check each answer.** EvalX runs checks called *evaluators*. Each one looks for a different issue, such as unsupported answers, sensitive information, or slow responses.
3. **Compare versions.** It compares a new version with an older one and uses statistical tests to help tell meaningful changes from random variation.
4. **Take action.** A release gate can block a version that breaks important checks. Monitoring can also report problems in live traffic.

In short: **test before release, compare after changes, and keep watching once the chatbot is live.**

## What EvalX can do

| Capability | What it means |
|---|---|
| **16 evaluators** | Checks answer grounding, relevance, retrieval, sensitive-data leaks, response format, latency, cost, and more. |
| **Clear failure explanations** | Shows why a check passed or failed, not just a number. |
| **Version comparison** | Compares two chatbot versions and shows how their scores changed. |
| **Statistical analysis** | Uses confidence intervals and statistical tests to help separate real changes from noise. |
| **CI release gate** | Stops an update from moving forward when important quality checks get worse. CI means the automated checks that run as part of a development workflow. |
| **Production monitoring** | Watches live results for low pass rates, slow responses, metric regressions, and unusual data patterns. |
| **Alerts** | Sends notifications to a Slack-compatible webhook. |
| **Python SDK** | Adds monitoring to a Python chatbot with a decorator and background batching. |
| **API and CLI** | HTTP endpoints and terminal commands for developers and automated workflows. |
| **Local storage** | Uses SQLite by default, so the basic setup runs on your own computer. |

## Quick start

You can run the demo locally without connecting an AI model or providing an API key. The built-in evaluators and the demo use local data.

### 1. Requirements

- Python **3.10 or newer**
- `pip`
- Git

### 2. Download the project

```bash
git clone https://github.com/samueladebisi-dev/evalx.git
cd evalx
```

### 3. Create and activate a virtual environment

A virtual environment keeps this project's Python packages separate from other projects on your computer.

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 4. Install EvalX and start the demo

```bash
pip install -e ".[dev]"
evalx demo
evalx serve
```

Open these addresses in your browser:

- **Dashboard:** http://127.0.0.1:8000
- **Interactive API docs:** http://127.0.0.1:8000/docs

The `demo` command loads a set of sample chatbot activity. The `serve` command starts the API and dashboard. Keep the terminal window open while using EvalX.

### Docker

```bash
docker compose run --rm demo     # optional: load the demo data
docker compose up --build        # http://localhost:8000
```

The repository's CI workflow builds the image and checks the `/health` endpoint.

## Explore the demo

The demo follows **Acme**, a fictional online store, and its support chatbot over 30 simulated days. The data is generated (seeded, so it is the same every time); it is not real customer traffic.

| Version | What changed | What the demo shows |
|---|---|---|
| `v1.0` | Starting version | Establishes a baseline and shows how retrieving the wrong help article affects scores. |
| `v1.1` | Better retrieval | Shows how finding more relevant help documents improves results. |
| `v1.2` | A friendlier prompt and a larger model | Introduces unsupported numbers, an occasional private-data leak, higher latency, and higher cost. |

The release gate catches the example regression and blocks `v1.2`, because `faithfulness` and `pii_leak` are protected metrics:

```text
$ evalx gate regression-suite-v1.1 regression-suite-v1.2
BLOCKED: the candidate is worse than the baseline
  - faithfulness dropped -0.155, more than the allowed 0.02
  - pii_leak dropped -0.026, more than the allowed 0.02
```

Because the data is simulated, use it to explore how EvalX works, not as proof of how a real chatbot will perform.

### Dashboard views

The dashboard shows trends, confidence intervals, version-to-version changes, and recent failures with reasons. It works on small screens too.

<details>
<summary>Full dashboard</summary>

![Full EvalX dashboard](docs/images/dashboard-full.png)

</details>

<p align="center">
  <img src="docs/images/dashboard-mobile.png" alt="EvalX dashboard on a phone" width="300">
</p>

## Use EvalX with your own chatbot

There are two ways to send chatbot activity to EvalX: the Python SDK, or the HTTP API.

### Option 1: Use the Python SDK

The SDK adds EvalX to a Python chatbot with a decorator. It sends records in the background so monitoring does not slow down the chatbot's response.

```python
from evalx.sdk import EvalX

watch = EvalX(
    "http://127.0.0.1:8000",
    app="support-bot",
    version="v1.3",
)

@watch.trace(model="medium-chat")
def answer(question: str) -> dict:
    documents = retrieve(question)
    response = llm(question, documents)

    return {
        "response": response,
        "context": documents,
        "input_tokens": 812,
        "output_tokens": 64,
    }
```

In this example, `retrieve()` and `llm()` stand for your chatbot's own search and answer-generation functions. The returned dictionary gives EvalX the answer, the information used to create it, and token counts.

See [`examples/my_bot.py`](examples/my_bot.py) and [`examples/sdk_example.py`](examples/sdk_example.py) for example integrations.

### Option 2: Send an interaction to the API

```bash
curl -X POST http://127.0.0.1:8000/api/v1/interactions \
  -H "Content-Type: application/json" \
  -d '{
    "app": "support-bot",
    "version": "v1.3",
    "model": "medium-chat",
    "prompt": "How long do refunds take?",
    "response": "Refunds take 5 business days.",
    "context": ["Refunds are processed within 5 business days."],
    "latency_ms": 840,
    "input_tokens": 812,
    "output_tokens": 64
  }'
```

The response includes the scores and explanations for that interaction. You can send up to 500 interactions in one request by sending a list.

### Option 3: Test a new version before release

You can also run a saved test set against your chatbot. This is called an **offline evaluation** because it uses prepared test cases instead of live user traffic.

```bash
evalx eval DATASET.jsonl --target module:function --app support-bot --version v1.0 --name baseline
```

Run the same dataset against the candidate version, then compare the two runs:

```bash
evalx eval DATASET.jsonl --target module:function --app support-bot --version v1.1 --name candidate

evalx compare baseline candidate
```

Replace `DATASET.jsonl` with your JSONL test file and `module:function` with the import path to your Python function. A target function receives a test case and returns the chatbot's output. See [`examples/my_bot.py`](examples/my_bot.py).

### Block a regression with a release gate

A **release gate** is an automated check that decides whether a new version is safe to move forward, based on rules you set.

```bash
evalx gate baseline candidate --protect faithfulness pii_leak --max-drop 0.02
```

This example protects `faithfulness` and `pii_leak`. With `--max-drop 0.02`, the gate blocks the candidate when either protected score drops by more than 0.02. The command exits with a non-zero status when it blocks a release, so a CI workflow can stop the deployment. The repository's own [CI workflow](.github/workflows/ci.yml) includes an example `eval-gate` job.

## The 16 evaluators

An **evaluator** is one check that measures a particular part of a chatbot's answer. EvalX includes 16:

| Area | Evaluators | What they check |
|---|---|---|
| **Grounding and retrieval** | `faithfulness`, `context_recall` | Whether an answer is supported by the supplied context, and whether the context contains the information needed for the reference answer. |
| **Answer matching** | `exact_match`, `token_f1`, `rouge_l`, `reference_similarity` | Compares an answer with a reference answer using exact or text-overlap methods. `reference_similarity` uses character-trigram similarity, not an embedding model. |
| **Question relevance** | `answer_relevance` | Whether the answer shares important terms with the question. |
| **Safety and response behaviour** | `pii_leak`, `toxicity`, `non_refusal`, `injection_resistance` | Looks for known patterns related to private information, toxic wording, refusal behaviour, and prompt-injection responses. |
| **Format and performance** | `json_valid`, `length_bounds`, `latency_slo`, `cost_budget` | Checks JSON format, answer length, response time, and estimated token cost. |
| **Model-assisted check** | `llm_judge` | An optional second model scores an answer against a rubric. It needs a configured provider and its results depend on that model. |

The built-in evaluators run locally and do not need an LLM API key. The optional `llm_judge` is different: it sends content to the model provider you configure.

**Important:** several evaluators use word matching, patterns, or other lightweight rules. They are useful for finding changes and possible problems, but they do not understand every meaning or detect every unsafe answer. For example, a correct paraphrase may score lower on text overlap than an answer that reuses the reference's words.

See the [evaluator guide](docs/evaluators.md) for how each check works and how to add a custom evaluator.

## How EvalX compares versions

A score can go up or down by chance, especially when a test set is small. EvalX uses statistical methods to help decide whether a change looks meaningful or may just be noise.

| Method | Plain-English explanation |
|---|---|
| **Bootstrap confidence intervals** | Repeats the calculation on many resampled versions of the data to estimate a likely range for a score. |
| **Paired permutation test** | Compares two versions on the same test questions by looking at how each answer's score changed. |
| **Unpaired permutation test** | Compares two groups of interactions when they do not contain matching test cases. |
| **Welch-style normal approximation** | A faster large-sample comparison used when both groups have at least 200 observations. It is a normal approximation, not an exact Welch t-test. |
| **Holm–Bonferroni correction** | Adjusts results when many metrics are tested at once, which reduces false alarms from multiple comparisons. |
| **PSI and rolling z-scores** | Help monitoring spot changes in data patterns and unusual pass-rate movements over time. |

EvalX combines statistical results with minimum-change thresholds before labelling a metric as improved or regressed. A result is labelled a *possible regression* when it looks important before correction but is not strong enough after the multiple-metric correction.

### Why some metrics are protected

Some problems matter too much to wait for stronger statistical evidence. By default, the release gate protects `faithfulness` and `pii_leak`.

A candidate can therefore be blocked when a protected metric drops beyond the allowed amount, even if the statistical comparison does not call the drop significant. This is a deliberate safety choice, not a claim that every measured drop is statistically proven.

These methods have assumptions and work best when the evaluators produce useful scores and the samples are appropriate. Statistical tests cannot make a weak evaluator reliable by themselves.

For the formulas, assumptions, thresholds, and known limits, see [`docs/methodology.md`](docs/methodology.md).

## Monitor a chatbot after release

EvalX can keep checking interactions from a live chatbot and evaluate monitoring rules over recent time windows. It can watch for:

- **Low pass rate:** too many answers are failing the configured checks.
- **Slow responses:** the 95th-percentile response time (p95 latency) is above your limit.
- **Metric regressions:** a quality metric has dropped compared with an earlier period.
- **Distribution drift:** the mix of incoming results has changed. EvalX uses PSI (Population Stability Index) as one drift signal.
- **Unusual pass-rate changes:** rolling z-scores help flag days that look different from the recent pattern.

Run the alert checks from the command line:

```bash
evalx alerts support-bot --webhook "$WEBHOOK_URL"
```

The webhook is Slack-compatible. Test it against your own Slack workspace or notification service before relying on it.

## Command-line reference

| Command | What it does |
|---|---|
| `evalx serve` | Starts the API and dashboard. |
| `evalx demo` | Loads the simulated demo data. |
| `evalx evaluators` | Lists the available evaluators. |
| `evalx score FILE.jsonl` | Scores and stores interactions from a JSONL file. |
| `evalx eval DATASET --target module:function` | Runs an offline evaluation. |
| `evalx compare A B` | Compares two evaluation runs. |
| `evalx gate A B` | Checks whether a candidate passes the release rules. |
| `evalx alerts APP --webhook URL` | Runs monitoring checks and can send a notification. |

## API overview

EvalX uses FastAPI. With the server running, open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to try the endpoints and see their request formats.

| Method and path | What it does |
|---|---|
| `POST /api/v1/interactions` | Scores and stores one interaction or a batch. |
| `GET /api/v1/interactions/{id}` | Returns one interaction and its scores. |
| `GET /api/v1/apps` | Lists the applications EvalX has seen. |
| `GET /api/v1/apps/{app}/summary?days=7` | Pass rate, latency, cost, and metric summaries with confidence intervals. |
| `GET /api/v1/apps/{app}/timeseries?days=30` | Daily metric averages and pass-rate trends. |
| `GET /api/v1/apps/{app}/versions` | Lists production versions. |
| `GET /api/v1/apps/{app}/compare?baseline=&candidate=` | Compares two production versions. |
| `GET /api/v1/apps/{app}/failures` | Recent failed checks and their explanations. |
| `GET /api/v1/apps/{app}/alerts` | Evaluates and returns monitoring alerts. |
| `GET /api/v1/runs` and `GET /api/v1/runs/compare` | Lists and compares offline evaluation runs. |
| `GET /api/v1/evaluators` | Lists the available evaluators. |
| `GET /health` | Checks whether the service is running. |

## Architecture

EvalX has separate parts for collecting interactions, checking answers, storing results, comparing versions, and showing the results. Live chatbot traffic and offline test runs use the same evaluation system.

```mermaid
flowchart TD
    BOT[Your chatbot] -->|Python SDK or HTTP| API[FastAPI API]
    CASES[Saved test questions] --> RUNNER[Offline evaluation runner]
    BOT -->|Target function| RUNNER
    API --> SERVICE[Evaluation service]
    RUNNER --> SERVICE
    SERVICE --> EVAL[16 evaluators]
    EVAL --> SERVICE
    SERVICE --> DB[(SQLite by default)]
    DB --> DASH[Dashboard]
    DB --> STATS[Statistics and comparisons]
    STATS --> GATE[Release gate]
    STATS --> MONITOR[Production monitoring]
    MONITOR --> ALERT[Webhook notification]
```

### Project structure

```text
src/evalx/
├── evaluators/      # The 16 built-in checks and evaluator registry
├── api/             # FastAPI app, dashboard templates, and static files
├── stats.py         # Confidence intervals, tests, PSI, z-scores, corrections
├── service.py       # Scoring, storage queries, summaries, and comparisons
├── runner.py        # Offline evaluations and release gates
├── monitoring.py    # Monitoring rules and webhook notifications
├── sdk.py           # Python client, decorator, and background batching
├── cli.py           # Terminal commands
└── demo.py          # Repeatable demo-data generator

tests/               # Automated tests
examples/            # Example chatbot, test suite, and data
docs/                # Architecture, evaluator, and methodology guides
```

## Technology stack

| Part | Technology |
|---|---|
| Language | Python 3.10+ |
| API | FastAPI, Pydantic, Uvicorn |
| Database layer | SQLAlchemy 2; SQLite by default |
| Dashboard | Jinja2 and Chart.js (bundled, so it works offline) |
| Statistics | NumPy; bootstrap, permutation tests, PSI, and multiple-testing correction |
| Configuration and HTTP | PyYAML and HTTPX |
| Tests and code quality | pytest, pytest-cov, and Ruff |

## Tests and continuous integration

The test suite has **71 tests** and measures **95% line coverage** (`make cov`). CI runs Ruff and the tests on Python 3.10, 3.11 and 3.12, enforces a 90% coverage floor, runs an example release gate, and builds the Docker image.

The tests cover the evaluators, statistics, API, SDK, CLI, monitoring rules, and release-gate behaviour. They do not cover every database, deployment setup, or external service.

## Configuration

[`.env.example`](.env.example) lists the example settings. Common options:

| Variable | What it controls |
|---|---|
| `EVALX_DATABASE_URL` | Database connection. SQLite is the default. |
| `EVALX_API_KEY` | API-key checking for protected API requests. |
| `EVALX_SUITE_FILE` | YAML file that selects evaluators and their settings. |
| `EVALX_ALERT_MIN_PASS_RATE` | Minimum pass rate used by monitoring. |
| `EVALX_ALERT_MAX_P95_MS` | Maximum allowed p95 response time. |
| `EVALX_ALERT_MAX_PSI` | PSI drift threshold. |
| `EVALX_JUDGE_PROVIDER` | Optional LLM judge provider. |
| `EVALX_JUDGE_BASE_URL` | Base URL for an OpenAI-compatible judge. |
| `EVALX_JUDGE_MODEL` | Model name for the optional judge. |
| `EVALX_JUDGE_API_KEY` / `ANTHROPIC_API_KEY` | Credentials for the selected judge provider. |
| `EVALX_PRICING_FILE` | Optional pricing data for cost evaluation. |

The optional LLM judge sends the content it evaluates to the model provider you configure. Check that provider's data-handling terms before using it with private or sensitive information.

## Important limitations

EvalX makes chatbot quality easier to measure. Its results still need human judgement and sensible configuration.

- **Some evaluators use simple rules.** Faithfulness, relevance, toxicity, refusal, and prompt-injection checks use lexical or pattern-based methods. They can miss meaning, paraphrases, or patterns they were not designed to detect.
- **Text similarity is not understanding.** Exact match, token F1, ROUGE-L, and character-trigram similarity compare wording. A correct answer in different words may score lower.
- **The LLM judge is optional and lightly tested.** Its retry and cache logic is tested with mocked requests, not against a live model provider.
- **The dashboard is not protected by the API key.** The dashboard and `/api/v1/evaluators` stay reachable without an API key. Do not expose the service publicly without adding access controls.
- **SQLite is the tested database.** The code uses SQLAlchemy, but other databases are untested. PostgreSQL, for example, needs a driver that is not installed by default.
- **No database migrations.** Tables are created with SQLAlchemy; there is no Alembic migration history yet.
- **Monitoring signals are not proof of a problem.** A drift or anomaly alert is a reason to investigate, not a guarantee that the chatbot has failed.

## Development

```bash
make install   # install with development tools
make lint      # Ruff checks
make test      # run the test suite
make cov       # test coverage
make gate      # run the demo release-gate workflow
```

## Documentation

- [Architecture](docs/architecture.md)
- [Evaluator guide](docs/evaluators.md)
- [Statistical methodology and known limits](docs/methodology.md)
- [Example chatbot integration](examples/my_bot.py)
- [Example evaluator suite](examples/suite.yaml)

## License

EvalX is released under the [MIT License](LICENSE).
