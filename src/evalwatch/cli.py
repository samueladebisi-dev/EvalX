"""Command line interface.

evalwatch serve                         run the API and dashboard
evalwatch demo                          load the simulated demo data
evalwatch evaluators                    list available evaluators
evalwatch score FILE.jsonl              score interactions from a file and store them
evalwatch eval DATASET --target mod:fn  run an offline evaluation
evalwatch compare BASELINE CANDIDATE    compare two offline runs
evalwatch gate BASELINE CANDIDATE       exit 1 if the candidate regressed (for CI)
evalwatch alerts APP [--webhook URL]    check monitoring rules now
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evalwatch import __version__, monitoring, runner, service
from evalwatch.config import get_settings
from evalwatch.db import init_db
from evalwatch.evaluators import registry
from evalwatch.schemas import Interaction


def _session(db_url: str | None):
    return init_db(db_url or get_settings().database_url)()


def _print_table(rows: Sequence[dict], cols: Sequence[str]) -> None:
    widths = [max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(_fmt(r.get(c)).ljust(w) for c, w in zip(cols, widths)))


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:+.4f}" if v < 0 else f"{v:.4f}"
    return "" if v is None else str(v)


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    if a.db:
        import os

        os.environ["EVALWATCH_DATABASE_URL"] = a.db
    uvicorn.run("evalwatch.api.app:create_app", factory=True, host=a.host, port=a.port, reload=a.reload)
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    from evalwatch import demo

    suite = service.load_suite(a.suite)
    with _session(a.db) as s:
        stats = demo.seed_database(s, suite, days=a.days, per_day=a.per_day, with_runs=not a.no_runs)
    print(
        f"Loaded {stats['interactions']:,} simulated interactions and {stats['runs']} evaluation runs "
        f"for app '{demo.APP}'. Start the dashboard with: evalwatch serve"
    )
    if a.write_dataset:
        print(f"Wrote {demo.write_dataset(a.write_dataset)}")
    return 0


def cmd_evaluators(a: argparse.Namespace) -> int:
    _print_table(registry.describe(), ["name", "requires", "doc"])
    return 0


def cmd_score(a: argparse.Namespace) -> int:
    suite = service.load_suite(a.suite)
    n = 0
    with _session(a.db) as s:
        for line in Path(a.file).read_text().splitlines():
            if line.strip():
                service.ingest(s, Interaction.model_validate_json(line), suite)
                n += 1
        s.commit()
    print(f"Scored and stored {n} interactions.")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    if a.target.startswith("demo:"):
        from evalwatch import demo

        target = demo.make_target(a.target.split(":", 1)[1])
    else:
        sys.path.insert(0, str(Path.cwd()))
        target = runner.load_target(a.target)
    cases = runner.load_dataset(a.dataset)
    suite = service.load_suite(a.suite)

    def progress(i: int, n: int) -> None:
        if i == n or i % 25 == 0:
            print(f"\r  scored {i}/{n}", end="", file=sys.stderr, flush=True)

    with _session(a.db) as s:
        run = runner.run_eval(
            s,
            cases,
            target,
            suite,
            app=a.app,
            version=a.version,
            name=a.name,
            dataset=Path(a.dataset).name,
            concurrency=a.concurrency,
            progress=progress,
        )
        print(file=sys.stderr)
        print(
            f"Run {run.name} ({run.id}): {run.summary['cases']} cases, pass rate {run.summary['pass_rate']:.1%}"
        )
        _print_table(run.summary["metrics"], ["evaluator", "n", "mean", "ci_low", "ci_high", "pass_rate"])
    return 0


def _report(a: argparse.Namespace) -> dict:
    with _session(a.db) as s:
        return runner.compare_runs(s, a.baseline, a.candidate)


def cmd_compare(a: argparse.Namespace) -> int:
    report = _report(a)
    if a.json:
        print(json.dumps(report, indent=2, default=str))
        return 0
    print(
        f"{report['baseline']['name']} ({report['baseline']['version']})  ->  "
        f"{report['candidate']['name']} ({report['candidate']['version']})\n"
    )
    _print_table(
        report["metrics"],
        ["evaluator", "baseline_mean", "candidate_mean", "delta", "ci_low", "ci_high", "p_value", "verdict"],
    )
    return 0


def cmd_gate(a: argparse.Namespace) -> int:
    report = _report(a)
    reasons = runner.gate(report, max_drop=a.max_drop, protected=a.protect)
    if reasons:
        print("BLOCKED: the candidate is worse than the baseline")
        for r in reasons:
            print(f"  - {r}")
        return 1
    print("PASSED: no regressions found")
    return 0


def cmd_alerts(a: argparse.Namespace) -> int:
    settings = get_settings()
    with _session(a.db) as s:
        alerts = monitoring.check(s, a.app, settings)
    if not alerts:
        print("No alerts.")
    for al in alerts:
        print(f"[{al.severity}] {al.rule}: {al.message}")
    if a.webhook and alerts:
        status = monitoring.notify(alerts, a.webhook, a.app)
        print(f"Webhook responded {status}")
    return 1 if any(al.severity == "critical" for al in alerts) and a.fail_on_critical else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalwatch", description="Evaluation and monitoring for LLM chatbots.")
    p.add_argument("--version", action="version", version=f"evalwatch {__version__}")
    p.add_argument("--db", help="database URL (default: $EVALWATCH_DATABASE_URL or sqlite:///./evalwatch.db)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="run the API and dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("demo", help="load simulated demo data")
    s.add_argument("--days", type=int, default=30)
    s.add_argument("--per-day", type=int, default=120)
    s.add_argument("--no-runs", action="store_true", help="skip the offline evaluation runs")
    s.add_argument("--suite", help="YAML suite file")
    s.add_argument("--write-dataset", metavar="PATH", help="also write the demo eval dataset as JSONL")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("evaluators", help="list evaluators")
    s.set_defaults(func=cmd_evaluators)

    s = sub.add_parser("score", help="score interactions from a JSONL file")
    s.add_argument("file")
    s.add_argument("--suite")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("eval", help="run an offline evaluation")
    s.add_argument("dataset", help="JSONL file with id, prompt, reference, context")
    s.add_argument("--target", required=True, help="'module:function', or 'demo:v1.1' for the demo bot")
    s.add_argument("--app", required=True)
    s.add_argument("--version", dest="version", required=True)
    s.add_argument("--name")
    s.add_argument("--suite")
    s.add_argument("--concurrency", type=int, default=4)
    s.set_defaults(func=cmd_eval)

    for name, fn, help_ in (
        ("compare", cmd_compare, "compare two runs"),
        ("gate", cmd_gate, "fail (exit 1) if the candidate regressed"),
    ):
        s = sub.add_parser(name, help=help_)
        s.add_argument("baseline", help="run id or name")
        s.add_argument("candidate", help="run id or name")
        if name == "compare":
            s.add_argument("--json", action="store_true")
        else:
            s.add_argument("--max-drop", type=float, default=0.02)
            s.add_argument(
                "--protect",
                nargs="*",
                default=["faithfulness", "pii_leak"],
                help="metrics that may not drop by more than --max-drop",
            )
        s.set_defaults(func=fn)

    s = sub.add_parser("alerts", help="check monitoring rules now")
    s.add_argument("app")
    s.add_argument("--webhook", help="Slack-compatible incoming webhook URL")
    s.add_argument("--fail-on-critical", action="store_true")
    s.set_defaults(func=cmd_alerts)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LookupError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
