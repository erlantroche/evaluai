"""Deterministic orchestrator (plain Python, not an LLM).

Pipeline for each attempt:
    Generator -> Verifier (different model, blind) -> SymPy check -> save
A question is discarded and regenerated (up to `max_retries` times) when the
Verifier disagrees, flags it as ill-posed, SymPy contradicts it, or the model
output is invalid. Every attempt is logged for metrics.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from evaluai import math_check
from evaluai.agents.generator import SUBTOPICS, GeneratorAgent
from evaluai.agents.verifier import VerifierAgent
from evaluai.config import Settings
from evaluai.db import Database
from evaluai.llm import GeminiClient, LLMClient, LLMError, LLMOutputError
from evaluai.schemas import Question, Topic, Verification, VerifiedQuestion, VerifierAnswer

logger = logging.getLogger(__name__)

DiscardReason = Literal["invalid_output", "ill_posed", "mismatch", "sympy_failed"]
Step = Literal["generating", "verifying", "checking", "accepted", "discarded"]
StepCallback = Callable[[Step, str], None]


def judge(
    question: Question,
    answer: VerifierAnswer,
    *,
    on_check: Callable[[str], None] | None = None,
) -> tuple[DiscardReason | Literal[""], str, math_check.MathCheckResult | None]:
    """The acceptance gate: (reason, detail, sympy result). An empty reason means accepted.

    Shared by generation and the red-team evaluation, so both apply exactly the same rule.
    """
    if not answer.well_posed:
        return "ill_posed", answer.reasoning[:300], None
    if answer.chosen_option != question.correct_option:
        detail = f"generator={question.correct_option} verifier={answer.chosen_option}"
        return "mismatch", detail, None
    if on_check:
        on_check(answer.answer_expression)
    check = math_check.check(question, answer.answer_expression)
    if check.status == "failed":
        return "sympy_failed", check.detail, check
    return "", "", check


def _no_op(step: Step, detail: str) -> None:
    pass


@dataclass(frozen=True)
class Attempt:
    accepted: bool
    reason: str = ""  # DiscardReason when not accepted
    detail: str = ""
    api_calls: int = 0
    seconds: float = 0.0


@dataclass
class GenerationResult:
    question: VerifiedQuestion | None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.question is not None

    @property
    def api_calls(self) -> int:
        return sum(a.api_calls for a in self.attempts)

    @property
    def seconds(self) -> float:
        return sum(a.seconds for a in self.attempts)


class Orchestrator:
    def __init__(
        self,
        db: Database,
        llm: LLMClient,
        *,
        generator_model: str,
        verifier_model: str,
        max_retries: int = 2,
        rng: random.Random | None = None,
    ) -> None:
        self.db = db
        self.llm = llm
        self.generator = GeneratorAgent(llm, generator_model)
        self.verifier = VerifierAgent(llm, verifier_model)
        self.max_retries = max_retries
        self.rng = rng or random.Random()

    @classmethod
    def from_settings(
        cls, settings: Settings, db: Database | None = None, *, patient: bool = False
    ) -> Orchestrator:
        """Build with the real Gemini client. `patient` retries longer (batch jobs)."""
        llm = (
            GeminiClient(settings.gemini_api_key, max_attempts=7, max_wait=60)
            if patient
            else GeminiClient(settings.gemini_api_key)
        )
        return cls(
            db or Database(settings.db_path),
            llm,
            generator_model=settings.generator_model,
            verifier_model=settings.verifier_model,
        )

    def generate_verified(
        self,
        topic: Topic,
        difficulty: int,
        *,
        syllabus: str = "",
        target: str = "",
        similar_to: str = "",
        subtopic: str | None = None,
        on_step: StepCallback | None = None,
    ) -> GenerationResult:
        """Generate one cross-verified question, or return a result with question=None.

        Raises:
            LLMError: quota, network or auth problems (logged as status "error").
        """
        subtopic = subtopic or self.rng.choice(SUBTOPICS[topic])
        notify = on_step or _no_op
        result = GenerationResult(question=None)

        for attempt_no in range(1, 2 + self.max_retries):
            calls_before, start = self.llm.stats.calls, time.perf_counter()
            reason, detail, verified = "", "", None
            try:
                notify("generating", f"attempt {attempt_no}")
                question = self.generator.generate(
                    topic,
                    difficulty,
                    subtopic=subtopic,
                    syllabus=syllabus,
                    target=target,
                    similar_to=similar_to,
                )
                notify("verifying", self.verifier.model)
                answer = self.verifier.solve(question.stem, question.options)
            except LLMOutputError as exc:
                reason, detail = "invalid_output", str(exc)
            except LLMError as exc:
                self.db.log_generation(
                    topic=topic,
                    difficulty=difficulty,
                    status="error",
                    reason=type(exc).__name__,
                    api_calls=self.llm.stats.calls - calls_before,
                    seconds=time.perf_counter() - start,
                )
                raise
            else:
                reason, detail, check = judge(
                    question, answer, on_check=lambda expr: notify("checking", expr)
                )
                if not reason:
                    verified = VerifiedQuestion(
                        question=question,
                        subtopic=subtopic,
                        generator_model=self.generator.model,
                        verifier_model=self.verifier.model,
                        math_check=check.status,
                        verification=Verification(
                            verifier_option=answer.chosen_option,
                            verifier_reasoning=answer.reasoning,
                            answer_expression=answer.answer_expression,
                            math_detail=check.detail,
                        ),
                    )

            attempt = Attempt(
                accepted=verified is not None,
                reason=reason,
                detail=detail,
                api_calls=self.llm.stats.calls - calls_before,
                seconds=time.perf_counter() - start,
            )
            result.attempts.append(attempt)
            self.db.log_generation(
                topic=topic,
                difficulty=difficulty,
                status="accepted" if attempt.accepted else "discarded",
                reason=reason,
                api_calls=attempt.api_calls,
                seconds=attempt.seconds,
            )
            if verified is not None:
                verified.id = self.db.save_question(verified)
                result.question = verified
                notify("accepted", f"#{verified.id}")
                return result
            notify("discarded", reason)
            logger.info("Discarded question (%s): %s", reason, detail)

        return result
