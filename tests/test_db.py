"""Tests for evaluai.db: question cache, reports and generation metrics."""

from functools import partial

import pytest

from evaluai.db import Database
from evaluai.schemas import Question, VerifiedQuestion

REPEATS = 10  # cached_question picks at random: repeat so a filtering leak shows up


@pytest.fixture
def db():
    database = Database()  # in-memory
    yield database
    database.close()


def make_item(topic="algebra", difficulty=1, stem="Resuelve 2x = 10", **extra) -> VerifiedQuestion:
    question = Question(
        stem=stem,
        options=["3", "4", "5", "6"],
        correct_option="C",
        solution_steps=["x = 10 / 2 = 5"],
        topic=topic,
        difficulty=difficulty,
    )
    return VerifiedQuestion(question=question, **extra)


# --- questions -------------------------------------------------------------


def test_save_and_get_roundtrip(db):
    item = make_item(
        generator_model="gen-model", verifier_model="ver-model", math_check="passed", source="demo"
    )
    qid = db.save_question(item)
    assert db.get_question(qid) == item.model_copy(update={"id": qid})
    assert db.count_questions() == 1


def test_get_unknown_question_returns_none(db):
    assert db.get_question(999) is None


def test_cached_question_filters_by_topic_and_difficulty(db):
    wanted = db.save_question(make_item(topic="geometry", difficulty=2))
    db.save_question(make_item(topic="geometry", difficulty=3))
    db.save_question(make_item(topic="algebra", difficulty=2))
    for _ in range(REPEATS):
        assert db.cached_question("geometry", 2).id == wanted
    assert db.cached_question("trigonometry", 2) is None


@pytest.mark.parametrize("exclude", [[], (), iter([])])
def test_cached_question_with_empty_exclude_list(db, exclude):
    qid = db.save_question(make_item())
    assert db.cached_question("algebra", 1, exclude_ids=exclude).id == qid


def test_cached_question_skips_excluded_ids(db):
    ids = [db.save_question(make_item(stem=f"Pregunta {n}")) for n in range(3)]
    for _ in range(REPEATS):
        assert db.cached_question("algebra", 1, exclude_ids=ids[:2]).id == ids[2]
    assert db.cached_question("algebra", 1, exclude_ids=ids) is None


def test_reported_question_excluded_from_cache(db):
    reported = db.save_question(make_item(stem="Pregunta mala"))
    kept = db.save_question(make_item(stem="Pregunta buena"))
    db.report_question(reported, "La respuesta correcta es otra")
    for _ in range(REPEATS):
        assert db.cached_question("algebra", 1).id == kept
    db.report_question(kept)
    assert db.cached_question("algebra", 1) is None
    assert db.get_question(reported) is not None  # still reachable by id


def test_file_database_creates_parent_folders_and_persists(tmp_path):
    path = tmp_path / "nested" / "dir" / "evaluai.db"
    database = Database(path)
    qid = database.save_question(make_item())
    database.close()
    assert path.is_file()

    reopened = Database(path)
    assert reopened.get_question(qid) is not None
    reopened.close()


# --- metrics ---------------------------------------------------------------


def test_metrics_on_empty_db_are_zero(db):
    m = db.metrics()
    assert (m.accepted, m.discarded, m.errors, m.api_calls, m.seconds) == (0, 0, 0, 0, 0.0)
    assert m.discard_rate == 0.0
    assert m.calls_per_question == 0.0
    assert m.seconds_per_question == 0.0
    assert m.discard_reasons == {}


def test_metrics_aggregate_generation_log(db):
    log = partial(db.log_generation, topic="algebra", difficulty=1)
    log(status="accepted", api_calls=2, seconds=3.0)
    log(status="accepted", api_calls=4, seconds=5.0)
    log(status="discarded", reason="verifier_mismatch", api_calls=2, seconds=1.0)
    log(status="discarded", reason="verifier_mismatch", api_calls=2, seconds=1.0)
    log(status="discarded", reason="math_check_failed", api_calls=2, seconds=2.0)
    log(status="error", reason="timeout", api_calls=1, seconds=4.0)

    m = db.metrics()
    assert (m.accepted, m.discarded, m.errors) == (2, 3, 1)
    assert m.discard_rate == pytest.approx(3 / 5)  # errors are not discards
    assert m.calls_per_question == pytest.approx(12 / 2)  # discarded attempts count too
    assert m.seconds_per_question == pytest.approx(12.0 / 2)
    assert m.error_calls == 1  # outages are reported apart, not hidden
    assert m.discard_reasons == {"verifier_mismatch": 2, "math_check_failed": 1}


def test_metrics_without_accepted_questions_do_not_divide_by_zero(db):
    db.log_generation(topic="algebra", difficulty=1, status="discarded", reason="x", api_calls=3)
    m = db.metrics()
    assert m.discard_rate == 1.0
    assert m.calls_per_question == 0.0
    assert m.seconds_per_question == 0.0
