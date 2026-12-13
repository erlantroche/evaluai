"""Command-line entry point.

uv run evaluai generate -n 10       # generate verified questions
uv run evaluai stats                # show all-time metrics
"""

from __future__ import annotations

import argparse
import logging
import sys

from evaluai.config import ConfigError, load_settings
from evaluai.db import Database, Metrics
from evaluai.llm import LLMError, LLMQuotaError
from evaluai.orchestrator import Orchestrator
from evaluai.schemas import TOPICS

MAX_ERRORS_IN_ROW = 3


def _print_metrics(title: str, m: Metrics) -> None:
    print(f"\n== {title} ==")
    print(f"accepted: {m.accepted} | discarded: {m.discarded} | errors: {m.errors}")
    print(f"discard rate: {m.discard_rate:.0%}")
    print(f"API calls per accepted question: {m.calls_per_question:.2f}")
    print(f"avg time per accepted question: {m.seconds_per_question:.1f}s")
    if m.discard_reasons:
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(m.discard_reasons.items()))
        print(f"discard reasons: {reasons}")


def cmd_generate(args: argparse.Namespace) -> int:
    settings = load_settings(require_llm=True)
    db = Database(settings.db_path)
    orch = Orchestrator.from_settings(settings, db, patient=True)
    print(f"Generator: {settings.generator_model} | Verifier: {settings.verifier_model}")

    accepted, discarded, calls, seconds, errors_in_row = 0, 0, 0, 0.0, 0
    for i in range(args.n):
        topic = args.topic or TOPICS[i % len(TOPICS)]
        difficulty = args.difficulty or (i // len(TOPICS)) % 3 + 1
        try:
            result = orch.generate_verified(topic, difficulty)
        except LLMQuotaError:
            print("\nGemini quota/rate limit reached. Stopping; try again in a few minutes.")
            break
        except LLMError as exc:
            errors_in_row += 1
            print(f"ERR  [{topic} d{difficulty}] {exc}")
            if errors_in_row >= MAX_ERRORS_IN_ROW:
                print("Too many errors in a row. Stopping; try again later.")
                break
            continue
        errors_in_row = 0
        discarded += sum(not a.accepted for a in result.attempts)
        calls += result.api_calls
        seconds += result.seconds
        tag = f"[{topic} d{difficulty}]"
        if result.question:
            accepted += 1
            q = result.question
            print(
                f"OK   {tag:<20} attempts={len(result.attempts)} calls={result.api_calls} "
                f"{result.seconds:.1f}s sympy={q.math_check} | {q.question.stem[:70]}"
            )
        else:
            reasons = ", ".join(a.reason for a in result.attempts)
            print(f"FAIL {tag:<20} all attempts discarded: {reasons}")

    _print_metrics(
        "this run",
        Metrics(accepted=accepted, discarded=discarded, api_calls=calls, seconds=seconds),
    )
    _print_metrics("all time", db.metrics())
    print(f"verified questions in DB: {db.count_questions()}")
    return 0 if accepted else 1


def cmd_stats(_: argparse.Namespace) -> int:
    settings = load_settings(require_llm=False)
    db = Database(settings.db_path)
    _print_metrics("all time", db.metrics())
    print(f"verified questions in DB: {db.count_questions()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evaluai", description="EvaluAI command line")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate cross-verified questions")
    gen.add_argument("-n", type=int, default=10, help="number of questions (default 10)")
    gen.add_argument("--topic", choices=TOPICS, help="fixed topic (default: rotate)")
    gen.add_argument("--difficulty", type=int, choices=(1, 2, 3), help="fixed difficulty")
    gen.set_defaults(func=cmd_generate)

    stats = sub.add_parser("stats", help="show generation metrics")
    stats.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
