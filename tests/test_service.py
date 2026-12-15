"""Application service: caching policy, fallbacks, answers and demo data (fake LLM)."""

from __future__ import annotations

import threading
from datetime import date, timedelta
from pathlib import Path

import pytest

from evaluai import service as service_module
from evaluai.config import Settings
from evaluai.db import Database
from evaluai.llm import LLMError, LLMQuotaError
from evaluai.schemas import VerifiedQuestion
from evaluai.service import (
    NOTICE_API,
    NOTICE_QUOTA,
    NOTICE_REPEAT,
    NOTICE_SLOW,
    EvaluAI,
    export_demo,
)
from tests.conftest import GEN_MODEL, VER_MODEL, FakeLLM, make_answer, make_question
from tests.test_planner_tutor import feedback

EXAM = date.today() + timedelta(days=10)


def settings(demo: bool) -> Settings:
    key = "" if demo else "test-key-not-real"
    return Settings(key, GEN_MODEL, VER_MODEL, demo, Path(":memory:"))


def seed(db: Database, n: int = 1, **kw) -> list[int]:
    return [
        db.save_question(VerifiedQuestion(question=make_question(stem=f"Pregunta {i}", **kw)))
        for i in range(n)
    ]


@pytest.fixture
def demo(db):
    return EvaluAI(settings(demo=True), db)


def live_service(db, responses):
    llm = FakeLLM(responses)
    bg = FakeLLM([])
    return EvaluAI(settings(demo=False), db, llm=llm, background_llm=bg), llm


def test_demo_mode_never_calls_llm(demo, db):
    seed(db)
    assert not demo.live and demo.tutor is None
    student = demo.create_student("Ana", EXAM)
    served = demo.next_question(student, "algebra", 1)
    assert served.from_cache and served.item.question.stem == "Pregunta 0"


def test_create_student_validates_name(demo):
    with pytest.raises(ValueError):
        demo.create_student("   ", EXAM)
    assert demo.create_student("  Ana  ", EXAM).name == "Ana"


def test_answered_questions_are_not_repeated_until_exhausted(demo, db):
    seed(db, 2)
    student = demo.create_student("Ana", EXAM)
    first = demo.next_question(student, "algebra", 1).item
    demo.answer(student, first, "B")
    second = demo.next_question(student, "algebra", 1).item
    assert second.id != first.id
    demo.answer(student, second, "B")
    repeat = demo.next_question(student, "algebra", 1)
    assert repeat.notice == NOTICE_REPEAT


def test_fallback_to_other_difficulty(demo, db):
    seed(db, 1, difficulty=3)
    student = demo.create_student("Ana", EXAM)
    served = demo.next_question(student, "algebra", 1)
    assert served.item.question.difficulty == 3


def test_returns_none_when_bank_is_empty(demo):
    assert demo.next_question(demo.create_student("Ana", EXAM), "geometry", 1) is None


def test_wrong_answer_in_demo_uses_fallback_and_is_recorded_unclassified(demo, db):
    seed(db)
    student = demo.create_student("Ana", EXAM)
    item = demo.next_question(student, "algebra", 1).item
    outcome = demo.answer(student, item, "A")
    assert not outcome.correct and outcome.correct_option == "B"
    assert outcome.error_type is None and outcome.feedback.explanation_steps
    assert db.answer_history(student.id)[0].error_type is None


def test_cached_tutor_feedback_is_reused(demo, db):
    (qid,) = seed(db)
    db.save_feedback(qid, "A", feedback(error_type="reading"))
    student = demo.create_student("Ana", EXAM)
    outcome = demo.answer(student, db.get_question(qid), "A")
    assert outcome.error_type == "reading"
    assert demo.mastery(student)[1].errors == {"reading": 1}


def test_correct_answer_has_no_feedback(demo, db):
    seed(db)
    student = demo.create_student("Ana", EXAM)
    outcome = demo.answer(student, demo.next_question(student, "algebra", 1).item, "B")
    assert outcome.correct and outcome.feedback is None


def test_live_generates_when_cache_is_empty(db):
    service, llm = live_service(db, [make_question(), make_answer()])
    student = service.create_student("Ana", EXAM)
    steps = []
    served = service.next_question(student, "algebra", 1, on_step=lambda s, d: steps.append(s))
    assert not served.from_cache and served.item.id is not None
    assert steps == ["generating", "verifying", "checking", "accepted"]


def test_live_serves_cache_first(db):
    seed(db, 3)
    service, llm = live_service(db, [])
    student = service.create_student("Ana", EXAM)
    assert service.next_question(student, "algebra", 1).from_cache
    assert llm.stats.calls == 0


@pytest.mark.parametrize(
    ("error", "notice"), [(LLMQuotaError("q"), NOTICE_QUOTA), (LLMError("x"), NOTICE_API)]
)
def test_live_api_failure_falls_back_to_cache(db, error, notice):
    seed(db, 1, difficulty=2)
    service, _ = live_service(db, [error])
    student = service.create_student("Ana", EXAM)
    served = service.next_question(student, "algebra", 1)
    assert served.from_cache and served.notice == notice


def test_live_tutor_feedback_is_cached_for_everyone(db):
    seed(db)
    service, llm = live_service(db, [feedback()])
    a = service.create_student("Ana", EXAM)
    b = service.create_student("Beto", EXAM)
    item = service.next_question(a, "algebra", 1).item
    assert service.answer(a, item, "C").error_type == "calculation"
    assert service.answer(b, item, "C").error_type == "calculation"
    assert llm.stats.calls == 1


def test_live_tutor_failure_falls_back(db):
    seed(db)
    service, _ = live_service(db, [LLMError("down")])
    student = service.create_student("Ana", EXAM)
    outcome = service.answer(student, service.next_question(student, "algebra", 1).item, "C")
    assert outcome.notice and outcome.error_type is None and outcome.feedback


def test_similar_prefers_same_subtopic_from_cache(demo, db):
    base = db.save_question(VerifiedQuestion(question=make_question(stem="Base"), subtopic="s1"))
    db.save_question(VerifiedQuestion(question=make_question(stem="Otra"), subtopic="s2"))
    db.save_question(VerifiedQuestion(question=make_question(stem="Gemela"), subtopic="s1"))
    student = demo.create_student("Ana", EXAM)
    served = demo.next_question(student, "algebra", 1, similar_to=db.get_question(base))
    assert served.item.question.stem == "Gemela"


def test_report_hides_question(demo, db):
    (qid,) = seed(db)
    demo.report(db.get_question(qid), "mal")
    assert db.cached_question("algebra", 1) is None


def test_plan_in_demo_mode_is_template(demo):
    plan = demo.plan(demo.create_student("Ana", EXAM))
    assert not plan.written_by_ai and plan.days


def test_demo_export_and_import_roundtrip(db, tmp_path):
    (qid,) = seed(db)
    db.save_feedback(qid, "A", feedback())
    path = tmp_path / "demo.json"
    assert export_demo(db, path) == 1

    fresh = Database()
    service = EvaluAI(settings(demo=True), fresh)
    assert service.load_demo(path) == 1
    assert service.load_demo(path) == 0  # idempotent
    item = fresh.all_questions()[0]
    assert item.source == "demo" and fresh.get_feedback(item.id, "A") is not None


def test_missing_demo_file_is_ignored(demo, tmp_path):
    assert demo.load_demo(tmp_path / "nope.json") == 0


def test_recommend_respects_chosen_topic(demo):
    student = demo.create_student("Ana", EXAM)
    assert demo.recommend(student, "geometry") == ("geometry", 1)
    topic, level = demo.recommend(student)
    assert level == 1


def test_demo_metrics_snapshot_used_until_this_server_generates(db, tmp_path):
    seed(db)
    db.log_generation(
        topic="algebra",
        difficulty=1,
        status="discarded",
        reason="mismatch",
        api_calls=2,
        seconds=5.0,
    )
    db.log_generation(topic="algebra", difficulty=1, status="accepted", api_calls=3, seconds=10.0)
    path = tmp_path / "demo.json"
    export_demo(db, path)

    fresh = Database()
    service = EvaluAI(settings(demo=True), fresh)
    service.load_demo(path)
    assert service.metrics_from_snapshot()
    assert service.metrics().discard_rate == 0.5
    assert service.metrics().discard_reasons == {"mismatch": 1}

    fresh.log_generation(topic="algebra", difficulty=1, status="accepted", api_calls=2, seconds=1.0)
    assert not service.metrics_from_snapshot()
    assert service.metrics().api_calls == 2


def test_models_in_use_falls_back_to_question_bank(db):
    service = EvaluAI(Settings("", "", "", True, Path(":memory:")), db)
    assert service.models_in_use() == ("", "")
    db.save_question(
        VerifiedQuestion(question=make_question(), generator_model="g", verifier_model="v")
    )
    assert service.models_in_use() == ("g", "v")
    assert EvaluAI(settings(demo=True), db).models_in_use() == (GEN_MODEL, VER_MODEL)


def test_students_get_a_random_token_to_survive_reloads(demo):
    ana = demo.create_student("Ana", EXAM)
    beto = demo.create_student("Beto", EXAM)
    assert len(ana.token) >= 16 and ana.token != beto.token
    assert str(ana.id) not in (ana.token, beto.token)
    assert demo.student_by_token(ana.token) == ana


@pytest.mark.parametrize("token", ["", "1", "x" * 200, "' OR 1=1 --", "abc def ghi jkl mno"])
def test_bad_tokens_find_nobody(demo, token):
    demo.create_student("Ana", EXAM)
    assert demo.student_by_token(token) is None


# --- a slow AI never blocks the student ----------------------------------
class SlowLLM(FakeLLM):
    """Blocks every call until `release` is set, like an overloaded API."""

    def __init__(self, responses):
        super().__init__(responses)
        self.release = threading.Event()

    def generate(self, **kwargs):
        assert self.release.wait(10), "test forgot to release the fake LLM"
        return super().generate(**kwargs)


@pytest.fixture
def slow_service(db, monkeypatch):
    monkeypatch.setattr(service_module, "LIVE_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(service_module, "TEXT_WAIT_SECONDS", 0.2)
    created = []

    def factory(responses):
        llm = SlowLLM(responses)
        service = EvaluAI(settings(demo=False), db, llm=llm)
        created.append((service, llm))
        return service, llm

    yield factory
    for service, llm in created:
        llm.release.set()
        service._live_pool.shutdown(wait=True)
        service._pool.shutdown(wait=True)


def test_slow_generation_serves_cache_and_saves_the_late_question(db, slow_service):
    seed(db)
    late = make_question(stem="Pregunta tardía: si $x + 1 = 5$, halla $x$.")
    service, llm = slow_service([late, make_answer()])
    student = service.create_student("Ana", EXAM, syllabus="ecuaciones")
    steps = []

    served = service.next_question(
        student, "algebra", 1, on_step=lambda s, d: steps.append((s, threading.current_thread()))
    )
    assert served.from_cache and served.notice == NOTICE_SLOW
    assert steps[0] == ("generating", threading.main_thread())  # safe to draw on screen

    llm.release.set()
    service._live_pool.shutdown(wait=True)
    assert db.has_stem(late.stem)


def test_slow_tutor_falls_back_then_keeps_its_explanation(db, slow_service):
    seed(db)
    service, llm = slow_service([feedback()])
    student = service.create_student("Ana", EXAM)
    item = db.all_questions()[0]

    outcome = service.answer(student, item, "A")
    assert not outcome.correct and outcome.notice and outcome.feedback.explanation_steps

    llm.release.set()
    service._live_pool.shutdown(wait=True)
    assert db.get_feedback(item.id, "A") is not None


def test_slow_planner_returns_the_base_plan(slow_service):
    service, _ = slow_service([LLMError("late")])
    plan = service.plan(service.create_student("Ana", EXAM))
    assert plan.days and not plan.written_by_ai
