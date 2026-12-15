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


def run(
    items: list[VerifiedQuestion],
    verifier: VerifierAgent,
    *,
    seed: int = 7,
    limit: int | None = None,
    resume: RedTeamReport | None = None,
    on_case: Callable[[Case, RedTeamReport], None] | None = None,
) -> RedTeamReport:
    """Plant one error per question and let the Verifier + gate judge it.

    An overloaded API only skips that case; quota, or several errors in a row, stops the
    run. Pass the saved report as `resume` to continue: answered cases are never asked
    again, and each question always gets the same planted error, so results can't be re-rolled.
    """
    report = RedTeamReport(
        verifier_model=verifier.model, run_date=date.today().isoformat(), seed=seed
    )
    if resume and (resume.verifier_model, resume.seed) == (verifier.model, seed):
        report.cases = list(resume.cases)
    done = {case.stem for case in report.cases}
    errors_in_row = 0
    for item in items:
        if limit is not None and report.total >= limit:
            break
        planted = plant_error(item.question, random.Random(f"{seed}:{item.question.stem}"))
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
