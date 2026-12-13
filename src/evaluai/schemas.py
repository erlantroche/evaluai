"""Pydantic models shared by agents, orchestrator and storage."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Topic = Literal["arithmetic", "algebra", "geometry", "trigonometry"]
OptionLetter = Literal["A", "B", "C", "D"]

TOPICS: tuple[Topic, ...] = ("arithmetic", "algebra", "geometry", "trigonometry")
LETTERS: tuple[OptionLetter, ...] = ("A", "B", "C", "D")
TOPIC_LABELS_ES: dict[str, str] = {
    "arithmetic": "Aritmética",
    "algebra": "Álgebra",
    "geometry": "Geometría",
    "trigonometry": "Trigonometría",
}

_OPTION_PREFIX = re.compile(r"^\s*([A-Da-d])\s*[).:\-]\s+")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


class Question(BaseModel):
    """A multiple-choice question as produced by the Generator."""

    stem: str = Field(description="Question statement in Spanish. Inline math may use $...$.")
    options: list[str] = Field(
        min_length=4, max_length=4, description="Exactly 4 options, in order A, B, C, D."
    )
    correct_option: OptionLetter
    solution_steps: list[str] = Field(min_length=1, description="Step-by-step solution in Spanish.")
    topic: Topic
    difficulty: int = Field(ge=1, le=3)

    @field_validator("stem")
    @classmethod
    def _stem_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("stem must not be empty")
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
        return cleaned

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

    reasoning: str = Field(description="Brief working, at most 6 short lines.")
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


class VerifiedQuestion(BaseModel):
    """A question that passed cross-model verification, as stored and served."""

    id: int | None = None
    question: Question
    generator_model: str = ""
    verifier_model: str = ""
    math_check: Literal["passed", "skipped"] = "skipped"
    source: Literal["generated", "demo"] = "generated"
