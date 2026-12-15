"""Red-team evaluation: planted errors, the shared gate, and the saved report (fake LLM)."""

from __future__ import annotations

import random

import pytest

from evaluai.agents.verifier import VerifierAgent
from evaluai.llm import LLMError, LLMQuotaError
from evaluai.redteam import (
    RedTeamReport,
    compare_path,
    load_comparison,
    load_report,
    plant_error,
    run,
)
from evaluai.schemas import VerifiedQuestion
from tests.conftest import VER_MODEL, FakeLLM, make_answer, make_question


def item(qid: int = 1, **overrides) -> VerifiedQuestion:
    return VerifiedQuestion(id=qid, question=make_question(**overrides))


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("Si $2x + 3 = 11$, halla $x$.", {"2", "3", "11"}),
        ("Un descuento del 15% sobre 360 soles.", {"15", "360"}),
        ("Calcula 0.15 por 1,5 y luego x2 + log_2.", set()),  # decimals and words untouched
        ("Halla $x^{2}$ si $x = 1$.", {"2"}),  # 1 is never changed
    ],
)
def test_plant_error_changes_one_whole_integer(stem, expected):
    question = make_question(stem=stem)
    planted = plant_error(question, random.Random(0))
    if not expected:
        assert planted is None
        return
    broken, change = planted
    old, new = change.split(" -> ")
    assert old in expected and int(new) > int(old)
    assert broken.stem != stem and broken.stem.count(new) >= 1
    assert broken.options == question.options
    assert broken.correct_option == question.correct_option


def test_caught_when_verifier_disagrees_or_flags_ill_posed():
    llm = FakeLLM([make_answer(chosen_option="C"), make_answer(well_posed=False)])
    report = run([item(1), item(2)], VerifierAgent(llm, VER_MODEL))
    assert report.total == 2 and report.caught == 2 and report.catch_rate == 1.0
    assert report.by_reason == {"mismatch": 1, "ill_posed": 1}
    # the Verifier saw the broken stem, never the key's solution
    for case, request in zip(report.cases, llm.requests, strict=True):
        assert case.stem in request["prompt"]
        assert "Dividimos entre 2" not in request["prompt"]


def test_missed_when_verifier_still_agrees_with_the_old_key():
    llm = FakeLLM([make_answer()])  # picks B, expression 4 (matches option B)
    report = run([item()], VerifierAgent(llm, VER_MODEL))
    assert report.caught == 0 and report.cases[0].reason == ""
    assert report.catch_rate == 0.0


def test_questions_without_numbers_are_skipped_and_limit_respected():
    llm = FakeLLM([make_answer(chosen_option="A")])
    items = [item(1, stem="¿Cuál es la definición de seno?"), item(2), item(3)]
    report = run(items, VerifierAgent(llm, VER_MODEL), limit=1)
    assert report.skipped_no_number == 1 and report.total == 1


def test_quota_stops_early_and_keeps_finished_cases():
    llm = FakeLLM([make_answer(chosen_option="A"), LLMQuotaError("429")])
    report = run([item(1), item(2), item(3)], VerifierAgent(llm, VER_MODEL))
    assert report.total == 1 and report.stopped_early.startswith("quota")


def test_report_roundtrip_and_bad_files(tmp_path):
    llm = FakeLLM([make_answer(chosen_option="D")])
    report = run([item()], VerifierAgent(llm, VER_MODEL))
    path = tmp_path / "redteam.json"
    path.write_text(report.to_json(), encoding="utf-8")
    loaded = load_report(path)
    assert isinstance(loaded, RedTeamReport)
    assert loaded.caught == 1 and loaded.cases[0].verifier_option == "D"
    assert loaded.verifier_model == VER_MODEL

    assert load_report(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert load_report(tmp_path / "bad.json") is None


def three_items() -> list[VerifiedQuestion]:
    return [item(i, stem=f"Pregunta {'abc'[i - 1]}: $2x + 3 = 11$, halla $x$.") for i in (1, 2, 3)]


def test_overloaded_api_skips_the_case_and_resume_only_asks_what_is_missing():
    first_llm = FakeLLM([make_answer(), LLMError("503"), make_answer(chosen_option="A")])
    first = run(three_items(), VerifierAgent(first_llm, VER_MODEL))
    assert (first.total, first.caught, first.unanswered) == (2, 1, 1)
    assert not first.stopped_early

    second_llm = FakeLLM([make_answer(chosen_option="C")])
    second = run(three_items(), VerifierAgent(second_llm, VER_MODEL), resume=first)
    assert len(second_llm.requests) == 1  # the miss is not asked again: no re-rolling
    assert (second.total, second.caught, second.unanswered) == (3, 2, 0)


def test_resume_is_ignored_for_another_verifier_model():
    first = run(three_items(), VerifierAgent(FakeLLM([make_answer()] * 3), VER_MODEL))
    other = run(three_items(), VerifierAgent(FakeLLM([make_answer()] * 3), "other"), resume=first)
    assert other.total == 3 and other.verifier_model == "other"


def test_several_errors_in_a_row_stop_the_run():
    report = run(three_items(), VerifierAgent(FakeLLM([LLMError("503")] * 3), VER_MODEL))
    assert report.total == 0 and report.stopped_early.startswith("error")


def test_comparison_uses_the_same_questions_and_skips_partial_reports(tmp_path):
    items = [item(1, stem="Halla $x$ si $2x = 8$."), item(2, stem="Halla $x$ si $3x = 12$.")]
    extra = item(3, stem="Halla $x$ si $5x = 20$.")

    def score(model, answers, questions):
        return run(questions, VerifierAgent(FakeLLM(answers), model))

    def save(report):
        path = compare_path(report.verifier_model, tmp_path)
        path.write_text(report.to_json(), encoding="utf-8")

    caught = {"chosen_option": "A"}
    main = score("strong/model", [make_answer(**caught)] * 2, items)
    # misses one shared question; its result on a question the main model never saw is ignored
    save(score("weak", [make_answer(), make_answer(**caught), make_answer()], [*items, extra]))
    save(score("partial", [make_answer(**caught)], items[:1]))
    save(main)  # the main model's own file must not be listed twice
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")

    scores = load_comparison(main, tmp_path)
    assert [(s.model, s.caught, s.total) for s in scores] == [
        ("strong/model", 2, 2),
        ("weak", 1, 2),
    ]
    assert [case.question_id for case in scores[1].missed] == [1]
    assert load_comparison(main, tmp_path / "missing") == [scores[0]]


def test_compare_path_is_a_safe_file_name(tmp_path):
    assert compare_path("../models/x y", tmp_path).parent == tmp_path


def test_reworded_question_keeps_its_planted_error():
    """Editing a stem in the bank must not re-roll its error or count the question twice."""
    first = run([item(1)], VerifierAgent(FakeLLM([make_answer(chosen_option="A")]), VER_MODEL))
    reworded = item(1, stem="Resuelve: si $2x + 3 = 11$, ¿cuánto vale $x$?")

    resumed = run([reworded], VerifierAgent(FakeLLM([]), VER_MODEL), resume=first)
    assert resumed.cases == first.cases

    other = run([reworded], VerifierAgent(FakeLLM([make_answer()]), "other"), reference=first)
    assert other.cases[0].stem == first.cases[0].stem

    unrelated = item(1, stem="Halla $x$ si $4x = 16$.", difficulty=3)  # same id, other database
    fresh = run([unrelated], VerifierAgent(FakeLLM([make_answer()]), "other"), reference=first)
    assert fresh.cases[0].stem != first.cases[0].stem
