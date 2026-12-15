"""Pydantic models shared by agents, orchestrator and storage."""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field, field_validator

Topic = Literal["arithmetic", "algebra", "geometry", "trigonometry"]
OptionLetter = Literal["A", "B", "C", "D"]
ErrorType = Literal["concept", "calculation", "reading"]

TOPICS: tuple[Topic, ...] = ("arithmetic", "algebra", "geometry", "trigonometry")
LETTERS: tuple[OptionLetter, ...] = ("A", "B", "C", "D")
TOPIC_LABELS_ES: dict[str, str] = {
    "arithmetic": "Aritmética",
    "algebra": "Álgebra",
    "geometry": "Geometría",
    "trigonometry": "Trigonometría",
}
ERROR_LABELS_ES: dict[str, str] = {
    "concept": "Concepto",
    "calculation": "Cálculo",
    "reading": "Lectura",
}

_OPTION_PREFIX = re.compile(r"^\s*([A-Da-d])\s*[).:\-]\s+")
_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")
_LATEX_TEXT = re.compile(r"\\(?:text|mathrm|operatorname|begin|end)\s*\{[^}]*\}|\\[a-zA-Z]+")
_PROSE_WORD = re.compile(r"[a-záéíóúüñ]{4,}")


# JSON escapes a model forgot to double: "\times" arrives as TAB + "imes", "\frac" as FF + "rac".
_LOST_ESCAPES = (
    (re.compile(r"\t(?=[a-zA-Z])"), r"\\t"),
    (re.compile(r"\x08"), r"\\b"),
    (re.compile(r"\f"), r"\\f"),
    (re.compile(r"\r(?=[a-zA-Z])"), r"\\r"),
    (re.compile(r"\n(?=eq\b)"), r"\\n"),
)
_EXTRA_BACKSLASHES = re.compile(r"\\{2,}(?=[a-zA-Z])")


def repair_latex(text: object) -> object:
    """Undo JSON escaping slips in model output, so formulas render instead of "imes"."""
    if not isinstance(text, str):
        return text
    for pattern, replacement in _LOST_ESCAPES:
        text = pattern.sub(replacement, text)
    if r"\begin" not in text:  # there, a double backslash is a real line break
        text = _EXTRA_BACKSLASHES.sub(r"\\", text)
    return text


MathText = Annotated[str, BeforeValidator(repair_latex)]


def check_math_delimiters(text: str) -> None:
    """Raise ValueError if `$` is used for money, which would render prose as a formula.

    Catches an odd number of `$`, and pairs such as "cuesta $18 y luego $16", where the
    text between two prices would be taken as math.
    """
    parts = _UNESCAPED_DOLLAR.split(text.replace("$$", "$"))
    if len(parts) % 2 == 0:
        raise ValueError("unbalanced $ (math delimiter); money must not use $")
    for math in parts[1::2]:
        if _PROSE_WORD.search(_LATEX_TEXT.sub(" ", math)):
            raise ValueError("prose between $ signs; money must not use $")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


class Question(BaseModel):
    """A multiple-choice question as produced by the Generator."""

    stem: MathText = Field(description="Question statement in Spanish. Inline math may use $...$.")
    options: list[MathText] = Field(
        min_length=4, max_length=4, description="Exactly 4 options, in order A, B, C, D."
    )
    correct_option: OptionLetter
    solution_steps: list[MathText] = Field(
        min_length=1, description="Step-by-step solution in Spanish."
    )
    topic: Topic
    difficulty: int = Field(ge=1, le=3)

    @field_validator("stem")
    @classmethod
    def _stem_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("stem must not be empty")
        check_math_delimiters(value)
        return value

    @field_validator("options")
    @classmethod
    def _clean_options(cls, value: list[str]) -> list[str]:
        # Strip "A) " style labels only if all four options carry them in order, so an
        # algebra option such as "a - b" is never mistaken for a label.
        labels = [_OPTION_PREFIX.match(option) for option in value]
        if all(labels) and [m.group(1).upper() for m in labels] == list(LETTERS):
            value = [_OPTION_PREFIX.sub("", option, count=1) for option in value]
        cleaned = [option.strip() for option in value]
        if any(not option for option in cleaned):
            raise ValueError("options must not be empty")
        if len({_normalize(option) for option in cleaned}) != len(cleaned):
            raise ValueError("options must be distinct")
        for option in cleaned:
            check_math_delimiters(option)
        return cleaned

    @field_validator("solution_steps")
    @classmethod
    def _steps_render(cls, value: list[str]) -> list[str]:
        for step in value:
            check_math_delimiters(step)
        return value

    @field_validator("correct_option", mode="before")
    @classmethod
    def _upper_letter(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @property
    def correct_index(self) -> int:
        return LETTERS.index(self.correct_option)

    @property
    def correct_text(self) -> str:
        return self.options[self.correct_index]

    def option_map(self) -> dict[str, str]:
        return dict(zip(LETTERS, self.options, strict=True))


class VerifierAnswer(BaseModel):
    """The Verifier's independent solution. It never sees the expected answer."""

    reasoning: MathText = Field(description="Brief working, at most 6 short lines.")
    chosen_option: OptionLetter
    well_posed: bool = Field(
        description="False if no option or more than one option is correct, or data is missing."
    )
    answer_expression: str = Field(
        description="Exact final numeric value as a SymPy expression (e.g. 'sqrt(3)/2'), "
        "or an empty string if the answer is not a single number."
    )

    @field_validator("chosen_option", mode="before")
    @classmethod
    def _upper_letter(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value


class Verification(BaseModel):
    """Trace of how a question was verified, shown to students and judges."""

    verifier_option: str = ""
    verifier_reasoning: str = ""
    answer_expression: str = ""
    math_detail: str = ""


class VerifiedQuestion(BaseModel):
    """A question that passed cross-model verification, as stored and served."""

    id: int | None = None
    question: Question
    subtopic: str = ""
    generator_model: str = ""
    verifier_model: str = ""
    math_check: Literal["passed", "skipped"] = "skipped"
    verification: Verification = Field(default_factory=Verification)
    source: Literal["generated", "demo"] = "generated"


class TutorFeedback(BaseModel):
    """The Tutor's explanation after a wrong answer."""

    error_type: ErrorType = Field(
        description="concept = misunderstood idea or formula; calculation = right method, "
        "arithmetic or algebra slip; reading = misread or misinterpreted the statement."
    )
    mistake_path: MathText = Field(
        default="",
        description="The wrong computation that gives exactly the chosen option, e.g. "
        "'15 - 9 = 6'. Empty if you cannot find one.",
    )
    diagnosis: MathText = Field(description="1-2 kind sentences on what likely went wrong.")
    explanation_steps: list[MathText] = Field(
        min_length=1, description="Step-by-step explanation in simple Spanish."
    )
    tip: MathText = Field(description="One short, memorable tip to avoid this mistake.")
    encouragement: str = Field(description="One short, warm sentence of encouragement.")


class Student(BaseModel):
    id: int | None = None
    token: str = ""  # random, unguessable; keeps the student across page reloads
    name: str
    target: str = ""
    exam_date: date
    syllabus: str = ""


class PlanDayText(BaseModel):
    """What the Planner LLM writes for one day (the schedule itself is computed in Python)."""

    day: int
    title: str = Field(description="Short title in Spanish.")
    activities: list[str] = Field(min_length=1, max_length=4, description="Concrete tasks.")


class PlanText(BaseModel):
    summary: str = Field(description="2-3 encouraging sentences in Spanish about the plan.")
    days: list[PlanDayText]
