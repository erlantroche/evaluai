"""Command-line entry point.

uv run evaluai generate -n 10       # generate verified questions
uv run evaluai stats                # show all-time metrics
uv run evaluai redteam              # plant errors, measure how many the Verifier catches
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluai import redteam
from evaluai.agents.tutor import TutorAgent
from evaluai.agents.verifier import VerifierAgent
from evaluai.config import ConfigError, load_settings
from evaluai.db import Database, Metrics
from evaluai.llm import GeminiClient, LLMError, LLMQuotaError
from evaluai.orchestrator import Orchestrator
from evaluai.schemas import LETTERS, TOPICS, VerifiedQuestion
from evaluai.service import DEMO_PATH, export_demo

MAX_ERRORS_IN_ROW = 3


def _print_metrics(title: str, m: Metrics) -> None:
    print(f"\n== {title} ==")
    print(f"accepted: {m.accepted} | discarded: {m.discarded} | errors: {m.errors}")
    print(f"discard rate: {m.discard_rate:.0%}")
    print(f"API calls per accepted question: {m.calls_per_question:.2f}")
    print(f"avg time per accepted question: {m.seconds_per_question:.1f}s")
    if m.errors:
        print(f"not counted above: {m.errors} runs cut by API errors ({m.error_calls} calls)")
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


def cmd_prepare_demo(args: argparse.Namespace) -> int:
    """Pre-compute Tutor feedback for every wrong option, then export the demo file."""
    settings = load_settings(require_llm=True)
    db = Database(settings.db_path)
    tutor = TutorAgent(
        GeminiClient(settings.gemini_api_key, max_attempts=7, max_wait=60),
        settings.generator_model,
    )
    pending = []
    for item in db.all_questions():
        cached = db.all_feedback(item.id)
        pending += [
            (item, letter)
            for letter in LETTERS
            if letter != item.question.correct_option
            and (letter not in cached or f"{item.id}{letter}" in args.redo)
        ]
    print(f"{len(pending)} explanations to generate")
    out_of_quota = threading.Event()

    def explain(item: VerifiedQuestion, letter: str) -> bool:
        if out_of_quota.is_set():
            return False
        try:
            db.save_feedback(item.id, letter, tutor.explain(item.question, letter))
        except LLMQuotaError:
            out_of_quota.set()
            return False
        except LLMError as exc:
            print(f"skip #{item.id} {letter}: {exc}")
            return False
        print(f"#{item.id} {letter} ready")
        return True

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        done = sum(pool.map(lambda task: explain(*task), pending))
    if out_of_quota.is_set():
        print("Quota reached.")
    print(
        f"{done} of {len(pending)} explanations generated"
        + ("; run again to finish" if done < len(pending) else "")
    )
    return _export(db, args.output)


def _export(db: Database, output: str) -> int:
    count = export_demo(db, Path(output))
    print(f"Exported {count} questions to {output}")
    return 0


def cmd_export_demo(args: argparse.Namespace) -> int:
    settings = load_settings(require_llm=False)
    return _export(Database(settings.db_path), args.output)


def cmd_redteam(args: argparse.Namespace) -> int:
    """Plant one error per verified question and measure how many the gate rejects."""
    settings = load_settings(require_llm=True)
    db = Database(settings.db_path)
    verifier = VerifierAgent(
        GeminiClient(settings.gemini_api_key, max_attempts=7, max_wait=60),
        settings.verifier_model,
    )
    print(f"Verifier: {settings.verifier_model}")

    output = redteam.compare_path(settings.verifier_model) if args.compare else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = None if args.fresh else redteam.load_report(output)
    if previous and previous.verifier_model != settings.verifier_model:
        print(
            f"{output} holds the results of {previous.verifier_model}. Use --compare to test "
            "another model, or --fresh to replace them.",
            file=sys.stderr,
        )
        return 1

    def save_and_show(case: redteam.Case, so_far: redteam.RedTeamReport) -> None:
        output.write_text(so_far.to_json(), encoding="utf-8")
        verdict = f"CAUGHT ({case.reason})" if case.caught else "MISSED"
        print(f"{verdict:<22} #{case.question_id:<3} {case.change:<12} | {case.stem[:70]}")

    report = redteam.run(
        db.all_questions(),
        verifier,
        seed=args.seed,
        limit=args.n,
        resume=previous,
        reference=redteam.load_report(redteam.REDTEAM_PATH) if args.compare else None,
        on_case=save_and_show,
    )
    if report.stopped_early:
        print(f"Stopped early: {report.stopped_early}. Run again to continue.")
    print(
        f"\ncaught {report.caught} of {report.total} planted errors ({report.catch_rate:.0%})"
        f" | by reason: {report.by_reason} | no API answer: {report.unanswered}"
        f" | skipped (no number): {report.skipped_no_number}"
    )
    if report.total:
        output.write_text(report.to_json(), encoding="utf-8")
        print(f"Saved to {output}")
    return 0 if report.total else 1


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

    prep = sub.add_parser("prepare-demo", help="cache Tutor feedback and export demo data")
    prep.add_argument("--output", default=str(DEMO_PATH))
    prep.add_argument(
        "--redo",
        nargs="+",
        default=[],
        metavar="ID",
        help="also rewrite these explanations, e.g. 19A 17C (kept if the API fails)",
    )
    prep.add_argument("--workers", type=int, default=4, help="parallel requests (default 4)")
    prep.set_defaults(func=cmd_prepare_demo)

    export = sub.add_parser("export-demo", help="export verified questions to the demo file")
    export.add_argument("--output", default=str(DEMO_PATH))
    export.set_defaults(func=cmd_export_demo)

    red = sub.add_parser("redteam", help="plant errors in verified questions; measure catches")
    red.add_argument("-n", type=int, default=None, help="max questions (default: all)")
    red.add_argument("--seed", type=int, default=7)
    red.add_argument("--output", default=str(redteam.REDTEAM_PATH))
    red.add_argument(
        "--compare",
        action="store_true",
        help="score another Verifier model: save to data/redteam_compare/<model>.json",
    )
    red.add_argument("--fresh", action="store_true", help="ignore the saved report and start over")
    red.set_defaults(func=cmd_redteam)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
