"""End-to-end UI tests with Streamlit's AppTest: demo mode, temporary DB, no API calls."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from evaluai.schemas import LETTERS
from evaluai.ui import common

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 30


@pytest.fixture(autouse=True)
def demo_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DEMO_MODE", "true")
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL_GENERATOR", "GEMINI_MODEL_VERIFIER"):
        monkeypatch.setenv(name, "")  # set (empty) so a local .env cannot fill them in
    monkeypatch.setenv("EVALUAI_DB_PATH", str(tmp_path / "test.db"))
    common.get_service.clear()
    yield
    common.get_service.clear()


def _page(name: str) -> None:
    """AppTest script that renders one page directly (AppTest cannot switch to it)."""
    import streamlit as st

    from evaluai.ui import home, how, nav, practice, progress

    st.navigation(nav.build(), position="hidden")
    {"home": home, "practice": practice, "progress": progress, "how": how}[name].render()


def open_page(name: str, student=None) -> AppTest:
    at = AppTest.from_function(_page, args=(name,), default_timeout=TIMEOUT)
    if student is not None:
        at.session_state["student"] = student
    return at.run()


def new_student():
    return common.get_service().create_student("Ana", date.today() + timedelta(days=10))


def assert_no_errors(at: AppTest) -> None:
    assert not at.exception, at.exception


def sign_up(name: str = "Ana") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.text_input[0].input(name)
    at.get("form_submit_button")[0].click().run()
    return at


def answer(at: AppTest, correct: bool) -> AppTest:
    question = at.session_state["served"].item.question
    letter = question.correct_option
    if not correct:
        letter = next(x for x in LETTERS if x != letter)
    at.radio[0].set_value(letter)
    at.get("form_submit_button")[0].click().run()
    return at


def test_signup_opens_practice_with_a_verified_question():
    at = sign_up()
    assert_no_errors(at)
    assert at.title[0].value == "Práctica"
    assert at.session_state["student"].name == "Ana"
    assert any("Verificada por 2 IAs" in m.value for m in at.markdown)
    assert at.radio[0].options and len(at.radio[0].options) == 4


def test_signup_requires_a_name():
    at = sign_up("   ")
    assert_no_errors(at)
    assert at.title[0].value == "EvaluAI"
    assert "nombre" in at.error[0].value


def test_wrong_answer_shows_tutor_explanation_and_similar_question():
    at = answer(sign_up(), correct=False)
    assert_no_errors(at)
    assert "La respuesta correcta es" in at.error[0].value
    assert any("Tutor te explica" in h.value for h in at.subheader)
    first = at.session_state["served"].item

    next(b for b in at.button if b.label == "Otra similar").click().run()
    assert_no_errors(at)
    second = at.session_state["served"].item
    assert second.id != first.id
    assert second.question.topic == first.question.topic
    assert at.session_state["outcome"] is None


def test_correct_answer_updates_score():
    at = answer(sign_up(), correct=True)
    assert_no_errors(at)
    assert at.success[0].value.startswith("¡Correcto!")
    assert at.session_state["score"] == (1, 1)
    next(b for b in at.button if b.label == "Siguiente pregunta").click().run()
    assert_no_errors(at)
    assert at.session_state["outcome"] is None


def test_answer_without_choice_asks_to_choose():
    at = sign_up()
    at.get("form_submit_button")[0].click().run()
    assert_no_errors(at)
    assert "Elige una opción" in at.warning[0].value


def test_practice_without_student_points_to_home():
    at = open_page("practice")
    assert_no_errors(at)
    assert at.info


def test_progress_shows_mastery_and_plan():
    service = common.get_service()
    student = new_student()
    item = service.db.all_questions()[0]
    service.answer(student, item, item.question.correct_option)

    at = open_page("progress", student)
    assert_no_errors(at)
    assert at.metric[0].value == "1"
    assert at.get("plotly_chart")

    next(b for b in at.button if b.label == "Crear mi plan").click().run()
    assert_no_errors(at)
    answered, plan = at.session_state["plan"]
    assert answered == 1 and plan.days and not plan.written_by_ai


def test_progress_without_answers_invites_to_practice():
    at = open_page("progress", new_student())
    assert_no_errors(at)
    assert not at.get("plotly_chart")
    assert any("Responde algunas preguntas" in i.value for i in at.info)


def test_how_it_works_page_renders_metrics():
    at = open_page("how")
    assert_no_errors(at)
    labels = [m.label for m in at.metric]
    assert "Descartadas por verificación" in labels
    assert "Preguntas en el banco" in labels


def test_reload_keeps_the_student_through_the_url_token():
    at = sign_up()
    token = at.query_params["s"]
    assert token == at.session_state["student"].token

    reloaded = AppTest.from_file(APP, default_timeout=TIMEOUT)
    reloaded.query_params["s"] = token
    reloaded.run()
    assert_no_errors(reloaded)
    assert reloaded.session_state["student"].name == "Ana"


def test_unknown_token_is_dropped_and_switching_student_clears_it():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["s"] = "not-a-real-token-123"
    at.run()
    assert_no_errors(at)
    assert "student" not in at.session_state
    assert "s" not in at.query_params

    at = sign_up()
    next(b for b in at.sidebar.button if b.label == "Cambiar de estudiante").click().run()
    assert_no_errors(at)
    assert "student" not in at.session_state
    assert "s" not in at.query_params


def test_streamlit_secrets_become_env_vars_without_overriding_real_ones(monkeypatch):
    monkeypatch.delenv("EVALUAI_TEST_SECRET", raising=False)
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.secrets["EVALUAI_TEST_SECRET"] = "from-secrets"
    at.secrets["DEMO_MODE"] = "false"  # already set to "true" by the fixture: must win
    at.secrets["lowercase_key"] = "ignored"
    at.run()
    assert_no_errors(at)
    assert os.environ["EVALUAI_TEST_SECRET"] == "from-secrets"
    assert os.environ["DEMO_MODE"] == "true"
    assert "lowercase_key" not in os.environ
    monkeypatch.delenv("EVALUAI_TEST_SECRET")


def test_how_it_works_shows_the_sabotage_test(monkeypatch, tmp_path):
    from evaluai import redteam

    case = redteam.Case(
        question_id=1,
        topic="algebra",
        difficulty=1,
        change="11 -> 13",
        stem="Si $2x + 3 = 13$, halla $x$.",
        key="B",
        caught=True,
        reason="mismatch",
        verifier_option="C",
        verifier_reasoning="2x = 10, x = 5.",
    )
    report = redteam.RedTeamReport(verifier_model="v", run_date="2026-12-14", cases=[case])
    path = tmp_path / "redteam.json"
    path.write_text(report.to_json(), encoding="utf-8")
    monkeypatch.setattr(redteam, "REDTEAM_PATH", path)

    at = open_page("how")
    assert_no_errors(at)
    assert any(s.value == "Prueba de sabotaje" for s in at.subheader)
    assert any(m.label == "Errores detectados" and m.value == "1 de 1" for m in at.metric)
    assert not any("qué modelo verifica" in s.value for s in at.subheader)  # nothing to compare


def test_how_it_works_compares_verifier_models(monkeypatch, tmp_path):
    from evaluai import redteam

    def report(model, caught):
        case = redteam.Case(
            question_id=1,
            topic="algebra",
            difficulty=1,
            change="11 -> 13",
            stem="Si $2x + 3 = 13$, halla $x$.",
            key="B",
            caught=caught,
            reason="mismatch" if caught else "",
            verifier_option="C" if caught else "B",
            verifier_reasoning="maybe it was meant to be 11",
        )
        return redteam.RedTeamReport(verifier_model=model, run_date="2026-12-15", cases=[case])

    main, weak = report("strong", True), report("weak", False)
    (tmp_path / "redteam.json").write_text(main.to_json(), encoding="utf-8")
    (tmp_path / "cmp").mkdir()
    (tmp_path / "cmp" / "weak.json").write_text(weak.to_json(), encoding="utf-8")
    monkeypatch.setattr(redteam, "REDTEAM_PATH", tmp_path / "redteam.json")
    monkeypatch.setattr(redteam, "COMPARE_DIR", tmp_path / "cmp")

    at = open_page("how")
    assert_no_errors(at)
    table = next(m.value for m in at.markdown if m.value.startswith("| Verificador"))
    assert "`strong` (el que usamos) | 1 de 1 | 100%" in table
    assert "`weak` | 0 de 1 | 0%" in table
    assert any("meant to be 11" in t.value for t in at.text)


def test_generation_steps_stay_visible(monkeypatch):
    from unittest.mock import MagicMock

    from evaluai.ui import practice

    pauses = []
    monkeypatch.setattr(practice.time, "sleep", pauses.append)
    slot = MagicMock()
    progress = practice._GenerationProgress(slot)
    progress.clear()
    assert pauses == []  # a cached question shows no status box and adds no wait

    for step, detail in [("generating", "attempt 1"), ("verifying", "model-b"), ("accepted", "")]:
        progress(step, detail)
    updates = slot.status.return_value.update.call_args_list
    assert len(updates) == 3 and all(call.kwargs["expanded"] for call in updates)
    progress.clear()
    assert pauses == [practice.RESULT_PAUSE_SECONDS]
