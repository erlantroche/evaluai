"""Shared test helpers: a fake LLM (no network, no quota) and factories."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from evaluai.db import Database
from evaluai.llm import UsageStats
from evaluai.orchestrator import Orchestrator
from evaluai.schemas import Question, VerifierAnswer

GEN_MODEL = "fake-generator-model"
VER_MODEL = "fake-verifier-model"


class FakeLLM:
    """Returns queued responses in order; an Exception in the queue is raised instead."""

    def __init__(self, responses: list[BaseModel | Exception] | None = None) -> None:
        self.responses = list(responses or [])
        self.requests: list[dict[str, Any]] = []
        self.stats = UsageStats()

    def generate(self, *, model: str, system: str, prompt: str, schema: type) -> Any:
        self.stats.calls += 1
        self.requests.append({"model": model, "system": system, "prompt": prompt, "schema": schema})
        if not self.responses:
            raise AssertionError("FakeLLM ran out of queued responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, schema), f"queued {type(item).__name__}, wanted {schema.__name__}"
        return item


def make_question(**overrides: Any) -> Question:
    data: dict[str, Any] = {
        "stem": "Si $2x + 3 = 11$, ¿cuál es el valor de $x$?",
        "options": ["3", "4", "5", "7"],
        "correct_option": "B",
        "solution_steps": ["Restamos 3: 2x = 8.", "Dividimos entre 2: x = 4."],
        "topic": "algebra",
        "difficulty": 1,
    }
    data.update(overrides)
    return Question(**data)


def make_answer(**overrides: Any) -> VerifierAnswer:
    data: dict[str, Any] = {
        "reasoning": "2x = 8, entonces x = 4.",
        "chosen_option": "B",
        "well_posed": True,
        "answer_expression": "4",
    }
    data.update(overrides)
    return VerifierAnswer(**data)


@pytest.fixture
def db() -> Database:
    database = Database()
    yield database
    database.close()


@pytest.fixture
def make_orchestrator(db: Database):
    def factory(responses: list[BaseModel | Exception]) -> tuple[Orchestrator, FakeLLM]:
        llm = FakeLLM(responses)
        orch = Orchestrator(db, llm, generator_model=GEN_MODEL, verifier_model=VER_MODEL)
        return orch, llm

    return factory
