"""Red-team evaluation of the verification gate.

Every question in the bank already passed verification, so the discard rate alone cannot
show whether the gate would catch a bad question. Here we plant one on purpose: a number in
the stem is changed while the options and the answer key stay the same, so the question no
longer matches its key, like a slip by the Generator. The Verifier solves it blind and the
same gate used in production (`orchestrator.judge`) decides. A good gate rejects them.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from evaluai.agents.verifier import VerifierAgent
from evaluai.llm import LLMError, LLMQuotaError
from evaluai.orchestrator import judge
from evaluai.schemas import Question, VerifiedQuestion

MAX_ERRORS_IN_ROW = 3
REDTEAM_PATH = Path(__file__).resolve().parents[2] / "data" / "redteam.json"
COMPARE_DIR = REDTEAM_PATH.parent / "redteam_compare"  # same test, other Verifier models

# Whole integers: not part of a word (x2, log_2) or of a decimal / thousands number (0.15, 1,5).
INTEGER = re.compile(r"(?<![\w.,])\d+(?!\d|[.,]\d)")


@dataclass
class Case:
    question_id: int
    topic: str
    difficulty: int
    change: str  # e.g. "360 -> 432"
    stem: str  # the stem with the planted error
    key: str  # the (now wrong) answer key that was kept
    caught: bool
    reason: str  # gate reason: ill_posed / mismatch / sympy_failed, or "" if accepted
    verifier_option: str
    verifier_reasoning: str


@dataclass
class RedTeamReport:
    verifier_model: str
    run_date: str
    cases: list[Case] = field(default_factory=list)
    seed: int = 7
    skipped_no_number: int = 0
    unanswered: int = 0  # the API failed, so these count neither as caught nor as missed
    stopped_early: str = ""

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def caught(self) -> int:
        return sum(c.caught for c in self.cases)

    @property
    def catch_rate(self) -> float:
        return self.caught / self.total if self.total else 0.0

    @property
    def by_reason(self) -> dict[str, int]:
        return dict(Counter(c.reason for c in self.cases if c.caught))

    def to_json(self) -> str:
        data = asdict(self)
        data["summary"] = {"total": self.total, "caught": self.caught, "by_reason": self.by_reason}
        return json.dumps(data, ensure_ascii=False, indent=1) + "\n"

    @classmethod
    def from_json(cls, text: str) -> RedTeamReport:
        data = json.loads(text)
        data.pop("summary", None)
        data["cases"] = [Case(**c) for c in data.get("cases", [])]
        return cls(**data)


@dataclass
class ModelScore:
    """How one Verifier model did on a fixed set of sabotaged questions."""

    model: str
    caught: int
    total: int
    missed: list[Case] = field(default_factory=list)


def plant_error(question: Question, rng: random.Random) -> tuple[Question, str] | None:
    """Change one integer (>= 2) in the stem, keeping options and key. None if there is none."""
    candidates = [m for m in INTEGER.finditer(question.stem) if int(m.group()) >= 2]
    if not candidates:
        return None
    match = rng.choice(candidates)
    old = int(match.group())
    new = old + 1 if old < 10 else old + max(old // 5, 1)
    stem = question.stem[: match.start()] + str(new) + question.stem[match.end() :]
    return question.model_copy(update={"stem": stem}), f"{old} -> {new}"


def _same_error(item: VerifiedQuestion, case: Case | None) -> tuple[Question, str] | None:
    """The error already planted in this question by an earlier run, if there is one."""
    question = item.question
    if case is None or (case.topic, case.difficulty, case.key) != (
        question.topic,
        question.difficulty,
        question.correct_option,
    ):
        return None  # ids come from another database: not the same question
    return question.model_copy(update={"stem": case.stem}), case.change


def run(
    items: list[VerifiedQuestion],
    verifier: VerifierAgent,
    *,
    seed: int = 7,
    limit: int | None = None,
    resume: RedTeamReport | None = None,
    reference: RedTeamReport | None = None,
    on_case: Callable[[Case, RedTeamReport], None] | None = None,
) -> RedTeamReport:
    """Plant one error per question and let the Verifier + gate judge it.

    An overloaded API only skips that case; quota, or several errors in a row, stops the
    run. Pass the saved report as `resume` to continue: answered cases are never asked
    again, and each question always gets the same planted error, so results can't be re-rolled.
    Pass another model's report as `reference` to reuse its exact planted errors, so every
    model sits the same exam even if a question was reworded in the bank since then.
    """
    report = RedTeamReport(
        verifier_model=verifier.model, run_date=date.today().isoformat(), seed=seed
    )
    if resume and (resume.verifier_model, resume.seed) == (verifier.model, seed):
        report.cases = list(resume.cases)
    done = {case.stem for case in report.cases}
    fixed = {case.question_id: case for case in (reference or report).cases}
    errors_in_row = 0
    for item in items:
        if limit is not None and report.total >= limit:
            break
        planted = _same_error(item, fixed.get(item.id or 0)) or plant_error(
            item.question, random.Random(f"{seed}:{item.question.stem}")
        )
        if planted is None:
            report.skipped_no_number += 1
            continue
        broken, change = planted
        if broken.stem in done:
            continue
        try:
            answer = verifier.solve(broken.stem, broken.options)
        except LLMQuotaError as exc:
            report.stopped_early = f"quota: {exc}"
            break
        except LLMError as exc:
            report.unanswered += 1
            errors_in_row += 1
            if errors_in_row >= MAX_ERRORS_IN_ROW:
                report.stopped_early = f"error: {exc}"
                break
            continue
        errors_in_row = 0
        reason, _, _ = judge(broken, answer)
        case = Case(
            question_id=item.id or 0,
            topic=broken.topic,
            difficulty=broken.difficulty,
            change=change,
            stem=broken.stem,
            key=broken.correct_option,
            caught=bool(reason),
            reason=reason,
            verifier_option=answer.chosen_option,
            verifier_reasoning=answer.reasoning,
        )
        report.cases.append(case)
        if on_case:
            on_case(case, report)
    return report


def load_report(path: Path = REDTEAM_PATH) -> RedTeamReport | None:
    if not path.exists():
        return None
    try:
        return RedTeamReport.from_json(path.read_text(encoding="utf-8"))
    except (ValueError, TypeError, KeyError):
        return None


def compare_path(model: str, directory: Path | None = None) -> Path:
    """One file per model, so testing another Verifier never overwrites the main report."""
    return (directory or COMPARE_DIR) / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.json"


def compare(main: RedTeamReport, others: list[RedTeamReport]) -> list[ModelScore]:
    """Score every model on exactly the questions the main Verifier answered, best first.

    A model that has not answered all of them is left out: a partial score isn't comparable.
    """
    stems = {case.stem for case in main.cases}
    scores = []
    for report in [main, *others]:
        cases = [case for case in report.cases if case.stem in stems]
        if len(cases) == len(stems) and stems:
            missed = [case for case in cases if not case.caught]
            scores.append(
                ModelScore(report.verifier_model, len(cases) - len(missed), len(cases), missed)
            )
    return sorted(scores, key=lambda score: -score.caught)  # stable: the main model wins ties


def load_comparison(main: RedTeamReport, directory: Path | None = None) -> list[ModelScore]:
    reports = [load_report(path) for path in sorted((directory or COMPARE_DIR).glob("*.json"))]
    others = [r for r in reports if r and r.verifier_model != main.verifier_model]
    return compare(main, others)
