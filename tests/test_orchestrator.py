"""Orchestrator pipeline tests with a fake LLM (no network, no quota)."""

from __future__ import annotations

import pytest

from evaluai.llm import LLMError, LLMOutputError, LLMQuotaError
from evaluai.schemas import Question, VerifierAnswer
from tests.conftest import GEN_MODEL, VER_MODEL, make_answer, make_question


def test_accepts_question_when_verifier_agrees(make_orchestrator, db):
    orch, llm = make_orchestrator([make_question(), make_answer()])

    result = orch.generate_verified("algebra", 1)

    assert result.ok and len(result.attempts) == 1 and result.api_calls == 2
    saved = db.get_question(result.question.id)
    assert saved.question.correct_option == "B"
    assert saved.math_check == "passed"
    assert (saved.generator_model, saved.verifier_model) == (GEN_MODEL, VER_MODEL)
    assert db.metrics().accepted == 1


def test_generator_and_verifier_use_different_models(make_orchestrator):
    orch, llm = make_orchestrator([make_question(), make_answer()])
    orch.generate_verified("algebra", 1)

    assert [r["model"] for r in llm.requests] == [GEN_MODEL, VER_MODEL]
    assert [r["schema"] for r in llm.requests] == [Question, VerifierAnswer]


def test_verifier_never_sees_the_answer_or_solution(make_orchestrator):
    question = make_question(solution_steps=["SECRET-STEP: x = 4."])
    orch, llm = make_orchestrator([question, make_answer()])
    orch.generate_verified("algebra", 1)

    verifier_prompt = llm.requests[1]["prompt"]
    assert question.stem in verifier_prompt
    assert "A) 3\nB) 4\nC) 5\nD) 7" in verifier_prompt
    assert "SECRET-STEP" not in verifier_prompt
    assert "correct" not in verifier_prompt.lower()


def test_mismatch_is_discarded_and_regenerated(make_orchestrator, db):
    orch, _ = make_orchestrator(
        [make_question(), make_answer(chosen_option="C"), make_question(), make_answer()]
    )

    result = orch.generate_verified("algebra", 1)

    assert result.ok
    assert [a.reason for a in result.attempts] == ["mismatch", ""]
    assert result.attempts[0].detail == "generator=B verifier=C"
    metrics = db.metrics()
    assert (metrics.accepted, metrics.discarded) == (1, 1)
    assert metrics.discard_reasons == {"mismatch": 1}


def test_gives_up_after_two_retries(make_orchestrator, db):
    orch, llm = make_orchestrator([make_question(), make_answer(chosen_option="A")] * 3)

    result = orch.generate_verified("algebra", 1)

    assert not result.ok and result.question is None
    assert len(result.attempts) == 3 and result.api_calls == 6
    assert db.count_questions() == 0
    assert db.metrics().discard_rate == 1.0
    assert llm.responses == []


def test_ill_posed_question_is_discarded(make_orchestrator):
    orch, _ = make_orchestrator(
        [make_question(), make_answer(well_posed=False), make_question(), make_answer()]
    )
    result = orch.generate_verified("algebra", 1)
    assert [a.reason for a in result.attempts] == ["ill_posed", ""]


def test_sympy_contradiction_is_discarded(make_orchestrator):
    # The Verifier picks B like the Generator, but its computed value (5) is option C.
    orch, _ = make_orchestrator(
        [make_question(), make_answer(answer_expression="5"), make_question(), make_answer()]
    )
    result = orch.generate_verified("algebra", 1)
    assert [a.reason for a in result.attempts] == ["sympy_failed", ""]


def test_non_numeric_question_is_accepted_with_sympy_skipped(make_orchestrator):
    question = make_question(options=["(x+1)(x+2)", "(x-1)(x-2)", "(x+1)(x-2)", "(x-1)(x+2)"])
    orch, _ = make_orchestrator([question, make_answer(answer_expression="")])
    result = orch.generate_verified("algebra", 1)
    assert result.ok and result.question.math_check == "skipped"


def test_invalid_output_is_discarded_and_retried(make_orchestrator):
    orch, _ = make_orchestrator([LLMOutputError("bad json"), make_question(), make_answer()])
    result = orch.generate_verified("algebra", 1)
    assert result.ok
    assert [a.reason for a in result.attempts] == ["invalid_output", ""]
    assert [a.api_calls for a in result.attempts] == [1, 2]


@pytest.mark.parametrize("error", [LLMQuotaError("quota"), LLMError("network")])
def test_api_errors_propagate_and_are_logged(make_orchestrator, db, error):
    orch, _ = make_orchestrator([make_question(), error])
    with pytest.raises(type(error)):
        orch.generate_verified("algebra", 1)
    metrics = db.metrics()
    assert (metrics.errors, metrics.accepted, metrics.discarded) == (1, 0, 0)


def test_orchestrator_enforces_requested_topic_and_difficulty(make_orchestrator):
    orch, _ = make_orchestrator([make_question(topic="geometry", difficulty=3), make_answer()])
    result = orch.generate_verified("algebra", 2)
    assert (result.question.question.topic, result.question.question.difficulty) == ("algebra", 2)
